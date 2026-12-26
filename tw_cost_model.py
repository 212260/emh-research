"""流動股高波動反轉策略的成本模型：加入借券／融券費用與市場對沖。

策略（只為量化可交易性）：Q3~Q5、前一日非漲跌停、個股處於自身高波動狀態的日子，
  依前一日報酬反向（前日跌買、前日漲放空）持有一日，每日等權。
對沖：以股票自身「截至前一日」250 日滾動 beta（至少 120 筆）乘以大盤報酬扣掉；
  期貨對沖成本 = 每日淨 beta 曝險絕對值 x 來回成本；樂觀 1.5bp（稅＋手續費＋滑價）、一般 3bp（再加基差／展期 1.5bp）、
  散戶 5bp。對沖報酬仍以大盤報酬代替期貨報酬，基差風險只以成本加成近似（沒有逐日期貨資料，不是實測）。保證金資金成本約 0.06bp／日，略。
成本情境（每筆來回，皆為假設，非實測）：
  證交稅 0.3%（賣出，多空皆有）；手續費 0.1425% x 2，折讓情境 0.3 倍；
  融券手續費 0.08%（僅空方）；借券／融券年費率 1%（樂觀）或 3%（一般），按 1/252 計；
  價差：基本情境假設買賣價差 = 1 檔跳動單位，來回 = 跳動單位／價格（依台股跳動單位級距）。
  敏感度（*_cs）：改用 Corwin-Schultz 高低價估計（tw_spread.py，截至前一日近 20 日平均，缺值退回 1 檔跳動單位），
  依流動性分層呈現；CS 雜訊大，只當敏感度。
年化：每日淨報酬乘 252 只是「每日全額換手的毛部位」上的機械加總，沒有資本基礎，不是年報酬；t 值在固定成本假設下沒有資訊量，
  故輸出改報每日淨報酬的標準誤（net_se_bp），並改名 net_sum252_pct_of_gross。
不計：放空限制（平盤以下不得放空）、券源不足、借券被召回、市場衝擊、稅制變動。這些都會讓結果更差。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fetch_tw import load_market, load_returns
from tw_pricelimit import flags
from tw_stocks import panel

OUT = Path(__file__).parent / "output"
HEDGE_RT = {"optimistic": 0.00015, "realistic": 0.0003, "retail": 0.0005, "realistic_cs": 0.0003, "retail_cs": 0.0005}
TAX = 0.003


def tick(p: pd.Series) -> pd.Series:
    return pd.Series(np.select([p < 10, p < 50, p < 100, p < 500, p < 1000], [0.01, 0.05, 0.1, 0.5, 1.0], 5.0), index=p.index)


def main() -> None:
    rets, _ = load_returns(True)
    mkt_log = load_market()
    mkt = np.expm1(mkt_log)  # 損益與對沖一律用算術報酬（與 tw_delist_check、tw_alpha_arith 一致）
    liq = pd.read_csv(OUT / "tw_liquidity_labels.csv", dtype={"stock_id": str})
    fl = flags(rets.columns, rets.index)
    cs = pd.read_parquet(Path(__file__).parent / "data/tw/cs_spread.parquet")
    cs["date"] = pd.to_datetime(cs["date"])

    # 截至前一日的滾動 beta（算術報酬）
    R = np.expm1(rets).reindex(mkt.index)
    beta = (R.rolling(250, min_periods=120).cov(mkt) / mkt.rolling(250, min_periods=120).var().to_numpy()[:, None]).shift(1)
    bl = beta.stack().rename("beta").reset_index()
    bl.columns = ["date", "stock_id", "beta"]

    base = panel(rets).reset_index().rename(columns={"index": "date"})
    base["year"] = pd.to_datetime(base["date"]).dt.year
    base = base.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    base = base.merge(fl, on=["stock_id", "date"], how="left").sort_values(["stock_id", "date"])
    base["limit"] = base["limit"].fillna(False).astype(bool)
    base["limit_lag"] = base["limit_prev"].fillna(False).astype(bool)  # 前一個「市場交易日」是否漲跌停
    s = base[(~base["limit_lag"]) & (base["q"] >= 3) & (base["H"] == 1) & (base["lag"] != 0)].copy()
    s = s.merge(bl, on=["date", "stock_id"], how="left")
    s["m"] = s["date"].map(mkt)
    s = s.dropna(subset=["beta", "m", "price_prev"])
    s["side"] = -np.sign(s["lag"])  # +1 買、-1 放空
    s["R"] = np.expm1(s["r"])  # panel 的 r 是對數報酬，轉成算術報酬
    s["gross"] = s["side"] * s["R"]
    s["hedged"] = s["side"] * (s["R"] - s["beta"] * s["m"])
    s["spread_rt"] = tick(s["price_prev"]) / s["price_prev"]
    s = s.merge(cs, on=["stock_id", "date"], how="left")
    s["spread_cs"] = s["cs20"].fillna(s["spread_rt"])
    s["share_cs_observed"] = s["cs20"].notna()
    short = (s["side"] < 0).astype(float)

    def cost(comm_mult: float, borrow_ann: float, spread) -> pd.Series:
        c = TAX + 2 * 0.001425 * comm_mult + short * (0.0008 + borrow_ann / 252)
        return c + (s[spread] if spread else 0.0)

    scen = {
        "optimistic": cost(0.3, 0.01, False),
        "realistic": cost(0.3, 0.03, "spread_rt"),
        "retail": cost(1.0, 0.03, "spread_rt"),
        "realistic_cs": cost(0.3, 0.03, "spread_cs"),
        "retail_cs": cost(1.0, 0.03, "spread_cs"),
    }

    def summarize(sub: pd.DataFrame, idx: pd.Index) -> dict:
        d = sub.copy()
        g = d.groupby("date")
        expo = g.apply(lambda x: (x["side"] * x["beta"]).mean())
        n = g.size()
        out = {
            "n_trades": int(len(d)),
            "avg_trades_per_day": round(float(n.mean()), 1),
            "short_share_pct": round(100 * float((d["side"] < 0).mean()), 1),
            "gross_unhedged_bp_per_trade": round(1e4 * float(d["gross"].mean()), 2),
            "gross_hedged_bp_per_trade": round(1e4 * float(d["hedged"].mean()), 2),
        }
        dh = g["hedged"].mean()
        out["hedged_daily_t"] = round(float(dh.mean() / (dh.std() / np.sqrt(len(dh)))), 2)
        for name, c in scen.items():
            cc = c.loc[d.index]
            net_day = (d["hedged"] - cc).groupby(d["date"]).mean() - HEDGE_RT[name] * expo.abs()
            out[name] = {
                "avg_cost_bp_per_trade": round(1e4 * float(cc.mean()), 1),
                "net_bp_per_day": round(1e4 * float(net_day.mean()), 2),
                "net_se_bp": round(1e4 * float(net_day.std() / np.sqrt(len(net_day))), 2),
                "net_sum252_pct_of_gross": round(100 * 252 * float(net_day.mean()), 1),
            }
        out["breakeven_edge_needed_bp_realistic"] = round(1e4 * float(scen["realistic"].loc[d.index].mean()), 1)
        return out

    # 價差敏感度：依流動性分層（Q3~Q5）呈現 CS 價差與 1 檔價差
    byq = s.groupby("q").agg(n=("q", "size"), tick_spread_bp=("spread_rt", "mean"), cs_spread_bp=("spread_cs", "mean"), cs_observed_pct=("share_cs_observed", "mean"))
    spread_by_q = {str(int(q)): {"n": int(r.n), "tick_spread_bp": round(1e4 * r.tick_spread_bp, 1), "cs_spread_bp": round(1e4 * r.cs_spread_bp, 1),
                                 "cs_observed_pct": round(100 * r.cs_observed_pct, 1)} for q, r in byq.iterrows()}
    res = {"return_basis": "arithmetic (expm1 of log returns) for stock, market, beta and hedge", "spread_by_liquidity_q": spread_by_q,
           "hedge_roundtrip_bp": {k: 1e4 * v for k, v in HEDGE_RT.items()}, "all_triggers": summarize(s, s.index)}
    thr = s["lag"].abs().quantile(0.9)
    res["top_decile_abs_lag"] = summarize(s[s["lag"].abs() > thr], s.index)
    res["long_leg_only_hedged"] = summarize(s[s["side"] > 0], s.index)
    res["short_leg_only_hedged"] = summarize(s[s["side"] < 0], s.index)
    (OUT / "tw_summary_cost_model.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
