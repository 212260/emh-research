"""自建台股 Fama-French 三因子（SMB、HML），每年 6 月底重新分組。

規則（事前凍結，與美國 FF 對齊但因資料限制有調整）：
  形成日：每年 6 月最後一個交易日（2006~2025），持有到次年 6 月底
  市值 = 該日未還原收盤價 × 已發行股數（TaiwanStockShareholding）
  B/M = 1 / PBR（TaiwanStockPER，TWSE 以最新已公布財報計算，所以無前視；與 FF 的前一年度會計年度淨值略有不同）
  條件：PBR>0、股數>0、收盤>0、形成日前 10 個交易日內有交易
  分組：全部樣本市值中位數切 S/B；B/M 用全部樣本 30%/70% 分位切 L/M/H（FF 用 NYSE 門檻；台股無對應，改用全樣本）
  6 個投組以形成日市值做權重（固定權重，不隨日漂移），日報酬由還原股價報酬計算
  SMB = (SL+SM+SH)/3 - (BL+BM+BH)/3；HML = (SH+BH)/2 - (SL+BL)/2
市場因子沿用含股利加權報酬指數（對數報酬），因子以對數報酬差計算，與個股迴歸口徑一致。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_tw import DIR, adj_returns, build_universe, load_market

OUT = Path(__file__).parent / "output"
YEARS = range(2006, 2026)
MIN_PER_CELL = 3  # 每個投組至少幾檔，否則該年因子缺值


def load_panel_data() -> tuple[dict, dict, dict, dict]:
    uni = build_universe(full=True)
    close, shares, pbr, rets = {}, {}, {}, {}
    for sid in uni["stock_id"]:
        paths = [DIR / f"{k}_{sid}.parquet" for k in ("px", "dv", "per", "sh")]
        if not all(p.exists() for p in paths):
            continue
        px, dv, per, sh = (pd.read_parquet(p) for p in paths)
        if px.empty or per.empty or sh.empty or "PBR" not in per or "NumberOfSharesIssued" not in sh:
            continue
        px = px.assign(date=pd.to_datetime(px["date"])).sort_values("date").drop_duplicates("date")
        px = px[px["Trading_Volume"] > 0]
        close[sid] = px.set_index("date")["close"].astype(float)
        shares[sid] = sh.assign(date=pd.to_datetime(sh["date"])).drop_duplicates("date").set_index("date")["NumberOfSharesIssued"].astype(float)
        pbr[sid] = per.assign(date=pd.to_datetime(per["date"])).drop_duplicates("date").set_index("date")["PBR"].astype(float)
        r, _ = adj_returns(px, dv)
        rets[sid] = r
    return close, shares, pbr, rets


def last_before(s: pd.Series, d: pd.Timestamp, max_gap_days: int) -> float:
    s = s.loc[:d]
    if s.empty or (d - s.index[-1]).days > max_gap_days:
        return np.nan
    return float(s.iloc[-1])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    close, shares, pbr, rets = load_panel_data()
    mkt = load_market()
    R = pd.DataFrame(rets)
    R = R.reindex(mkt.index)
    simple = np.expm1(R)
    days = mkt.index
    factors, counts = [], []
    for y in YEARS:
        june = days[(days.year == y) & (days.month == 6)]
        if len(june) == 0:
            continue
        d = june[-1]
        rows = []
        for sid in close:
            c = last_before(close[sid], d, 14)
            n = last_before(shares[sid], d, 14)
            b = last_before(pbr[sid], d, 30)
            if np.isnan(c) or np.isnan(n) or np.isnan(b) or c <= 0 or n <= 0 or b <= 0:
                continue
            rows.append((sid, c * n, 1.0 / b))
        f = pd.DataFrame(rows, columns=["sid", "mcap", "bm"]).set_index("sid")
        if len(f) < 60:
            continue
        size_cut = f["mcap"].median()
        lo, hi = f["bm"].quantile([0.3, 0.7])
        f["S"] = np.where(f["mcap"] <= size_cut, "S", "B")
        f["V"] = np.where(f["bm"] <= lo, "L", np.where(f["bm"] > hi, "H", "M"))
        f["cell"] = f["S"] + f["V"]
        start = d + pd.Timedelta(days=1)
        end = pd.Timestamp(f"{y + 1}-06-30")
        hold = days[(days >= start) & (days <= end)]
        port = {}
        ok = True
        for cell, g in f.groupby("cell"):
            if len(g) < MIN_PER_CELL:
                ok = False
            w = g["mcap"]
            sub = simple.loc[hold, g.index]
            valid = sub.notna()
            wsum = valid.mul(w, axis=1).sum(axis=1).replace(0, np.nan)
            port[cell] = np.log1p((sub.fillna(0).mul(w, axis=1)).sum(axis=1) / wsum)
        counts.append({"year": y, "n": len(f), **{c: int((f.cell == c).sum()) for c in sorted(f.cell.unique())}})
        if not ok or len(port) < 6:
            continue
        P = pd.DataFrame(port)
        smb = P[["SL", "SM", "SH"]].mean(axis=1) - P[["BL", "BM", "BH"]].mean(axis=1)
        hml = P[["SH", "BH"]].mean(axis=1) - P[["SL", "BL"]].mean(axis=1)
        factors.append(pd.DataFrame({"SMB": smb, "HML": hml}))
    fac = pd.concat(factors).dropna()
    fac.to_parquet(DIR / "ff3_tw.parquet")
    pd.DataFrame(counts).to_csv(OUT / "ff3_tw_counts.csv", index=False)

    ann = fac.mean() * 252 * 100
    tstat = fac.mean() / fac.std() * np.sqrt(len(fac))
    j = fac.join(mkt, how="inner")
    summary = {
        "n_days": int(len(fac)),
        "period": [str(fac.index[0].date()), str(fac.index[-1].date())],
        "stocks_in_formation_median": int(pd.DataFrame(counts)["n"].median()),
        "SMB_ann_mean_pct": round(float(ann["SMB"]), 2),
        "HML_ann_mean_pct": round(float(ann["HML"]), 2),
        "SMB_t_naive": round(float(tstat["SMB"]), 2),
        "HML_t_naive": round(float(tstat["HML"]), 2),
        "corr_SMB_mkt": round(float(j["SMB"].corr(j["mkt"])), 2),
        "corr_HML_mkt": round(float(j["HML"].corr(j["mkt"])), 2),
        "corr_SMB_HML": round(float(fac["SMB"].corr(fac["HML"])), 2),
    }
    import json

    (OUT / "ff3_tw_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
