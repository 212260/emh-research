"""檢驗：最不流動股票（Q1）的高波動延續，是不是價格漲跌幅限制或低價股跳動單位造成。

漲跌停定義（2026-12-19 修正）：前收（參考價）= close - spread；漲跌幅上限 2015-06-01 前 7%、之後 10%；
  理論漲停價 = 前收×(1+上限) 依升降單位無條件捨去；跌停價 = 前收×(1-上限) 無條件進位；
  漲停／跌停 = 收盤價等於理論漲停價／跌停價。舊規則（收在日內高低點且漲跌幅 >= 上限-1%）會把「收最高但沒鎖停」誤判為漲停，
  已改為僅保留 limit_old 欄供比對。
假說 1（限價）：漲跌停截斷當日反應、隔日接續，造成正自相關。
  檢驗：排除「t-1 日或 t 日為漲跌停」的觀測後，Q1 高波動交互項是否縮小。
假說 2（低價股／跳動單位）：低價股報酬被離散的跳動單位污染。
  檢驗：依前一日原始收盤價分 <10、10~50、>=50 三層，看交互項是否只在低價層。
事前判準：排除後縮小 >=50% = 限價是主因；<25% = 不是主因。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fetch_tw import load_returns
from tw_stocks import panel

DIR = Path(__file__).parent / "data/tw"
OUT = Path(__file__).parent / "output"
CUT = pd.Timestamp("2015-06-01")


def tick_size(price) -> np.ndarray:
    """台股股票升降單位（價位區間 -> 檔位）。"""
    p = np.asarray(price, dtype=float)
    return np.select([p < 10, p < 50, p < 100, p < 500, p < 1000], [0.01, 0.05, 0.1, 0.5, 1.0], default=5.0)


def limit_prices(prev: np.ndarray, pct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """理論漲停價／跌停價：前收（參考價）×(1±漲跌幅)，漲停無條件捨去、跌停無條件進位到升降單位。"""
    up_raw, dn_raw = prev * (1 + pct), prev * (1 - pct)
    tu, td = tick_size(up_raw), tick_size(dn_raw)
    up = np.floor(up_raw / tu + 1e-9) * tu
    dn = np.ceil(dn_raw / td - 1e-9) * td
    return up, dn


def flags(sids, calendar=None) -> pd.DataFrame:
    """limit = 收盤等於理論漲停價／跌停價（鎖停）；limit_old = 舊規則（收在日內高低點且漲跌幅 >= 上限-1%），僅供比對。"""
    parts = []
    for sid in sids:
        px = pd.read_parquet(DIR / f"px_{sid}.parquet", columns=["date", "close", "spread", "max", "min", "Trading_Volume"])
        px = px[(px["Trading_Volume"] > 0) & (px["close"] > 0)].copy()
        px["date"] = pd.to_datetime(px["date"])
        px = px.drop_duplicates("date")
        prev = px["close"] - px["spread"]
        raw = px["spread"] / prev.where(prev > 0)
        pct = np.where(px["date"] >= CUT, 0.10, 0.07)
        lim = pct - 0.01
        px["limit_old"] = ((px["close"] == px["max"]) & (raw >= lim)) | ((px["close"] == px["min"]) & (raw <= -lim))
        up, dn = limit_prices(prev.to_numpy(), pct)
        ok = (prev > 0).to_numpy()
        c = px["close"].to_numpy()
        px["limit"] = ok & ((np.abs(c - up) < 1e-6) | (np.abs(c - dn) < 1e-6))
        px["price_prev"] = prev
        px["stock_id"] = sid
        parts.append(px[["stock_id", "date", "limit", "limit_old", "price_prev"]])
    out = pd.concat(parts).sort_values(["stock_id", "date"]).reset_index(drop=True)
    if calendar is not None:
        # limit_prev = 「前一個市場交易日」是否漲跌停；前一個交易日該股沒成交則為 False（這類觀測在 panel 中因 lag 缺值已被剔除）
        pos = pd.Series(pd.DatetimeIndex(calendar).get_indexer(out["date"]), index=out.index).where(lambda s: s >= 0)
        g = out.groupby("stock_id")
        consecutive = (pos - pos.groupby(out["stock_id"]).shift(1)) == 1
        out["limit_prev"] = g["limit"].shift(1).where(consecutive, False).fillna(False).astype(bool)
    return out


def coef(df: pd.DataFrame) -> dict:
    codes = pd.factorize(df.index)[0]
    res = sm.OLS(df["r"], sm.add_constant(df[["lag", "H", "HL"]])).fit(cov_type="cluster", cov_kwds={"groups": codes})
    return {"coef": round(float(res.params["HL"]), 4), "t": round(float(res.tvalues["HL"]), 2), "n": int(len(df))}


def main() -> None:
    rets, _ = load_returns(True)
    liq = pd.read_csv(OUT / "tw_liquidity_labels.csv", dtype={"stock_id": str})
    fl = flags(rets.columns, rets.index)
    base = panel(rets).reset_index().rename(columns={"index": "date"})
    base["year"] = pd.to_datetime(base["date"]).dt.year
    base = base.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    base = base.merge(fl, on=["stock_id", "date"], how="left").sort_values(["stock_id", "date"])
    base["limit"] = base["limit"].fillna(False).astype(bool)
    base["limit_lag"] = base["limit_prev"].fillna(False).astype(bool)
    base["any_limit"] = base["limit"] | base["limit_lag"]
    base = base.set_index("date")

    out = {"limit_day_share_pct_by_q": {int(q): round(100 * float(x["limit"].mean()), 2) for q, x in base.groupby("q")}}
    res = {}
    for q in (1, 3, 5):
        d = base[base["q"] == q]
        keep = d[~d["any_limit"]]
        b, k = coef(d), coef(keep)
        res[q] = {
            "baseline": b,
            "excl_limit_adjacent": k,
            "shrink_pct": round(100 * (1 - k["coef"] / b["coef"]), 1),
            # 只用 t-1 已知資訊排除（不依 t 日結果篩選，避免截斷依變數造成偏誤）
            "excl_prev_day_limit_only": coef(d[~d["limit_lag"]]),
            "shrink_pct_prev_day_only": round(100 * (1 - coef(d[~d["limit_lag"]])["coef"] / b["coef"]), 1),
            "only_limit_adjacent": coef(d[d["any_limit"]]) if d["any_limit"].sum() > 5000 else None,
            "share_obs_limit_adjacent_pct": round(100 * float(d["any_limit"].mean()), 2),
        }
    out["limit_test_by_q"] = res

    tiers = {"lt10": (0, 10), "10to50": (10, 50), "ge50": (50, 1e9)}
    pr = {}
    for q in (1, 3, 5):
        d = base[base["q"] == q]
        pr[q] = {}
        for name, (lo, hi) in tiers.items():
            s = d[(d["price_prev"] >= lo) & (d["price_prev"] < hi)]
            pr[q][name] = coef(s) if len(s) > 20000 else {"n": int(len(s)), "note": "too few"}
    out["price_tier_by_q"] = pr
    # Q1 的低價股占比（說明分層是否與流動性重疊）
    d1 = base[base["q"] == 1]
    out["q1_price_share_pct"] = {n: round(100 * float(((d1["price_prev"] >= lo) & (d1["price_prev"] < hi)).mean()), 1) for n, (lo, hi) in tiers.items()}

    (OUT / "tw_summary_pricelimit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
