"""穩健性：流動股（Q3~Q5）在「排除前一日漲跌停」後出現的高波動反轉。

這是探索性發現（看過結果才檢驗），所以判準事前寫死：
  穩健 = 分期（2015 前／後）、剔除危機、縮尾後，交互項都為負且 t < -2，
         且逐年係數為負的年份占比 >= 75%；
  可交易 = 扣除台灣現貨交易成本後，每筆平均報酬仍 > 0。
策略（僅為量化可交易性，不是建議）：高波動日、前一日非漲跌停的 Q3~Q5 股票，
  依前一日報酬反向持有一日（前日跌就買、前日漲就賣），等權；每筆成本用單邊買賣稅與手續費估計。
成本：證交稅 0.3%（賣出），手續費 0.1425% x2（買賣各一次，不計折讓），做空另有借券費未計入（會更差）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fetch_tw import load_returns
from tw_pricelimit import flags
from tw_stocks import panel

OUT = Path(__file__).parent / "output"
CRISES = [("2008-09-01", "2009-06-30"), ("2020-02-15", "2020-12-31")]
COST_ROUND_TRIP = 0.003 + 2 * 0.001425  # 0.585%


def build(rets, liq, fl, clip=False) -> pd.DataFrame:
    base = panel(rets, clip=clip).reset_index().rename(columns={"index": "date"})
    base["year"] = pd.to_datetime(base["date"]).dt.year
    base = base.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    base = base.merge(fl[["stock_id", "date", "limit", "limit_prev"]], on=["stock_id", "date"], how="left").sort_values(["stock_id", "date"])
    base["limit"] = base["limit"].fillna(False).astype(bool)
    base["limit_lag"] = base["limit_prev"].fillna(False).astype(bool)  # 前一個「市場交易日」是否漲跌停
    return base[(~base["limit_lag"]) & (base["q"] >= 3)].set_index("date")  # 主要樣本：流動股、前日非漲跌停


def coef(df: pd.DataFrame) -> dict:
    codes = pd.factorize(df.index)[0]
    res = sm.OLS(df["r"], sm.add_constant(df[["lag", "H", "HL"]])).fit(cov_type="cluster", cov_kwds={"groups": codes})
    return {"coef": round(float(res.params["HL"]), 4), "t": round(float(res.tvalues["HL"]), 2), "n": int(len(df))}


def main() -> None:
    rets, _ = load_returns(True)
    liq = pd.read_csv(OUT / "tw_liquidity_labels.csv", dtype={"stock_id": str})
    fl = flags(rets.columns, rets.index)
    d = build(rets, liq, fl)
    out = {"primary_Q3to5": coef(d), "primary_Q5_only": coef(d[d["q"] == 5]), "primary_Q4_only": coef(d[d["q"] == 4]), "primary_Q3_only": coef(d[d["q"] == 3])}

    m = pd.Series(True, index=d.index)
    for a, b in CRISES:
        m[(d.index >= a) & (d.index <= b)] = False
    out["excl_crises"] = coef(d[m.to_numpy()])
    out["before_2015"] = coef(d[d.index < "2015-01-01"])
    out["from_2015"] = coef(d[d.index >= "2015-01-01"])
    out["winsorized_1_99"] = coef(build(rets, liq, fl, clip=True))

    yrs = {}
    for y, g in d.groupby(d.index.year):
        yrs[int(y)] = coef(g)["coef"]
    out["by_year_coef"] = yrs
    out["share_years_negative_pct"] = round(100 * float(np.mean([v < 0 for v in yrs.values()])), 1)

    # 交易成本：高波動日、依前一日報酬反向
    s = d[d["H"] == 1].copy()
    s = s[s["lag"] != 0]
    s["pnl"] = -np.sign(s["lag"]) * np.expm1(s["r"])  # 損益用算術報酬（r 為對數報酬）
    daily = s.groupby(s.index)["pnl"].mean()
    n_trades = int(len(s))
    out["strategy"] = {
        "return_basis": "arithmetic (expm1 of log return); interaction regressions above use log returns",
        "n_trades": n_trades,
        "gross_mean_per_trade_bp": round(1e4 * float(s["pnl"].mean()), 2),
        "gross_daily_mean_bp": round(1e4 * float(daily.mean()), 2),
        "gross_daily_t": round(float(daily.mean() / (daily.std() / np.sqrt(len(daily)))), 2),
        "cost_round_trip_bp": round(1e4 * COST_ROUND_TRIP, 1),
        "net_mean_per_trade_bp": round(1e4 * float(s["pnl"].mean() - COST_ROUND_TRIP), 2),
        "breakeven_cost_bp": round(1e4 * float(s["pnl"].mean()), 2),
    }
    big = s[s["lag"].abs() > s["lag"].abs().quantile(0.9)]
    out["strategy_top_decile_abs_lag"] = {
        "gross_mean_per_trade_bp": round(1e4 * float(big["pnl"].mean()), 2),
        "net_mean_per_trade_bp": round(1e4 * float(big["pnl"].mean() - COST_ROUND_TRIP), 2),
        "n_trades": int(len(big)),
    }
    (OUT / "tw_summary_reversal_robust.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
