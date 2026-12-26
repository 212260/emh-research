"""驗證：最不流動股票的「alpha 為正、高波動延續」是不是非同步交易（價格調整延遲）造成的。

若是非同步交易，應該看到：
  1. 不流動組無成交日比例高、單筆報酬跨多個交易日（gap>1）。
  2. 個股報酬與「落後」的市場報酬正相關（Dimson 落後 beta 明顯 > 0），
     用 Dimson 加總 beta（落後 0,1,2 期）重算 alpha，alpha 會縮小。
  3. 高波動交互項在：(a) 控制市場落後報酬後、(b) 只留「連續兩期都是單日報酬」的乾淨樣本後，明顯縮小。
若這些處理後 Q1 的交互項仍然顯著，則非同步交易不是主因（但仍不代表可交易）。
事前判準：交互項縮小一半以上 = 主要由非同步交易解釋；縮小不到 1/4 = 不是主因；其間 = 部分。
注意：沒成交的日子在資料中就是缺列，所以單筆報酬 = 相鄰兩個有成交日之間的報酬。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fetch_tw import load_market, load_returns
from tw_stocks import MIN_OBS_YEAR, panel

OUT = Path(__file__).parent / "output"


def clustered(df: pd.DataFrame, cols: list[str]) -> dict:
    codes = pd.factorize(df.index)[0]
    res = sm.OLS(df["r"], sm.add_constant(df[cols])).fit(cov_type="cluster", cov_kwds={"groups": codes})
    return {"coef": round(float(res.params["HL"]), 4), "t": round(float(res.tvalues["HL"]), 2), "n": int(len(df))}


def dimson_alpha(rets: pd.DataFrame, mkt: pd.Series, liq: pd.DataFrame) -> dict:
    X = pd.concat({"m0": mkt, "m1": mkt.shift(1), "m2": mkt.shift(2)}, axis=1)
    rows = []
    for sid in rets.columns:
        d = pd.concat([rets[sid].rename("r"), X], axis=1, join="inner").dropna()
        for yr, g in d.groupby(d.index.year):
            if len(g) < MIN_OBS_YEAR:
                continue
            y = g["r"].to_numpy()
            a0 = np.linalg.lstsq(np.c_[np.ones(len(g)), g["m0"]], y, rcond=None)[0]
            a1 = np.linalg.lstsq(np.c_[np.ones(len(g)), g[["m0", "m1", "m2"]]], y, rcond=None)[0]
            rows.append({"stock_id": sid, "year": int(yr), "alpha_plain": a0[0] * 252, "beta_plain": a0[1],
                         "alpha_dimson": a1[0] * 252, "beta_dimson": a1[1:].sum(), "beta_lag": a1[2:].sum()})
    t = pd.DataFrame(rows).merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    g = t.groupby("q")
    return {
        int(q): {
            "n": int(len(x)),
            "beta_plain": round(float(x["beta_plain"].mean()), 3),
            "beta_dimson_sum": round(float(x["beta_dimson"].mean()), 3),
            "beta_lagged_part": round(float(x["beta_lag"].mean()), 3),
            "alpha_plain_pct": round(100 * float(x["alpha_plain"].mean()), 2),
            "alpha_dimson_pct": round(100 * float(x["alpha_dimson"].mean()), 2),
        }
        for q, x in g
    }


def main() -> None:
    rets, _ = load_returns(True)
    mkt = load_market()
    liq = pd.read_csv(OUT / "tw_liquidity_labels.csv", dtype={"stock_id": str})
    out = {}

    # 1. 無成交日與跨日報酬
    pos = pd.Series(np.arange(len(mkt)), index=mkt.index)
    rows = []
    for sid in rets.columns:
        r = rets[sid].dropna()
        p = pos.reindex(r.index).dropna()
        gap = p.diff().dropna()
        for yr, g in gap.groupby(gap.index.year):
            rows.append({"stock_id": sid, "year": int(yr), "mean_gap": float(g.mean()), "multi_day_share": float((g > 1).mean())})
    gt = pd.DataFrame(rows).merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    out["gap_by_q"] = {int(q): {"mean_gap_days": round(float(x["mean_gap"].mean()), 3),
                                "share_returns_spanning_multiple_days_pct": round(100 * float(x["multi_day_share"].mean()), 1)}
                       for q, x in gt.groupby("q")}

    # 2. Dimson alpha
    out["dimson_by_q"] = dimson_alpha(rets, mkt, liq)

    # 3. 高波動交互項：基準 / 控制落後市場 / 乾淨樣本
    base = panel(rets).reset_index().rename(columns={"index": "date"})
    base["year"] = pd.to_datetime(base["date"]).dt.year
    base = base.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    base["m0"] = base["date"].map(mkt)
    base["m1"] = base["date"].map(mkt.shift(1))
    base["m2"] = base["date"].map(mkt.shift(2))
    base["pos"] = base["date"].map(pos)
    base = base.sort_values(["stock_id", "date"])
    gap = base.groupby("stock_id")["pos"].diff()
    base["clean"] = (gap == 1) & (gap.groupby(base["stock_id"]).shift(1) == 1)
    base["HM1"] = base["H"] * base["m1"]
    base = base.dropna(subset=["m0", "m1", "m2"]).set_index("date")
    res = {}
    for q in range(1, 6):
        d = base[base["q"] == q]
        c = d[d["clean"]]
        res[q] = {
            "baseline": clustered(d, ["lag", "H", "HL"]),
            "control_market_lags": clustered(d, ["lag", "H", "HL", "m0", "m1", "m2", "HM1"]),
            "clean_sample": clustered(c, ["lag", "H", "HL"]),
            "clean_plus_controls": clustered(c, ["lag", "H", "HL", "m0", "m1", "m2", "HM1"]),
        }
        b = res[q]["baseline"]["coef"]
        res[q]["shrink_pct_controls"] = round(100 * (1 - res[q]["control_market_lags"]["coef"] / b), 1)
        res[q]["shrink_pct_clean_plus_controls"] = round(100 * (1 - res[q]["clean_plus_controls"]["coef"] / b), 1)
    out["highvol_interaction_by_q"] = res
    (OUT / "tw_summary_nonsync.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
