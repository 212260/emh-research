"""重算個股年 alpha：改用算術報酬並扣無風險利率（回應委員會「水準被高估」的批評）。

先前：對數報酬、rf=0。對數報酬含波動拖累（約 -σ²/2），rf=0 則讓平均 alpha 偏高。
這裡：
  個股與市場改為算術報酬 R = exp(r) - 1；SMB/HML 為多空組合的對數報酬差，近似以 exp(f)-1 還原（誤差遠小於 alpha 的量級，但不精確）。
  無風險利率：沒有可靠免費來源（FinMind 利率資料集需付費層級），所以不猜歷史曲線，改用常數情境 0%、1%、2%（年化，除以 252 後逐日扣除）。
  台灣隔夜／一年期短率在 2009~2021 多低於 1%，2006~2008 與 2023 年後約 1.5~2%，因此 1% 為合理中間值（此為印象，非查證資料）。
規格同先前：每股每曆年一個視窗（>=150 筆）、HAC lag 5 + t 分配、BH-FDR、alpha 年化 x252。
CAPM 為全市場樣本（同 tw_stocks.py full）；FF3 因子自 2006-07 起（同 tw_ff3_alpha.py）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from efficiency import bh_reject
from fetch_tw import load_market, load_returns

OUT = Path(__file__).parent / "output"
LAGS, MIN_OBS, ALPHA = 5, 150, 0.05


def alpha_p(y: np.ndarray, Xc: np.ndarray) -> tuple[float, float]:
    n, k = Xc.shape
    XtXi = np.linalg.inv(Xc.T @ Xc)
    b = XtXi @ (Xc.T @ y)
    u = Xc * (y - Xc @ b)[:, None]
    S = u.T @ u
    for l in range(1, LAGS + 1):
        G = u[l:].T @ u[:-l]
        S += (1 - l / (LAGS + 1)) * (G + G.T)
    V = XtXi @ S @ XtXi
    t = b[0] / np.sqrt(V[0, 0])
    return float(b[0]), float(2 * stats.t.sf(abs(t), n - k))


def run(R: pd.DataFrame, F: pd.DataFrame, rf_ann: float) -> pd.DataFrame:
    rf = rf_ann / 252
    rows = []
    for sid in R.columns:
        d = pd.concat([R[sid].rename("r"), F], axis=1, join="inner").dropna()
        for yr, g in d.groupby(d.index.year):
            if len(g) < MIN_OBS:
                continue
            y = g["r"].to_numpy() - rf
            X = g[F.columns].to_numpy().copy()
            X[:, 0] -= rf  # 只有市場欄扣 rf；SMB/HML 為多空組合不扣
            a, p = alpha_p(y, np.column_stack([np.ones(len(g)), X]))
            rows.append((sid, int(yr), a * 252, p))
    return pd.DataFrame(rows, columns=["stock_id", "year", "alpha_ann", "p"])


def summ(t: pd.DataFrame, uni: pd.DataFrame, liq: pd.DataFrame) -> dict:
    t = t.merge(uni[["stock_id", "delisted"]], on="stock_id")
    t["bh"] = bh_reject(t["p"].to_numpy(), ALPHA)
    g = t.groupby("delisted")["alpha_ann"].mean()
    q = t.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"]).groupby("q")["alpha_ann"].mean()
    return {
        "n_tests": int(len(t)),
        "mean_alpha_pct": round(100 * float(t["alpha_ann"].mean()), 2),
        "median_alpha_pct": round(100 * float(t["alpha_ann"].median()), 2),
        "share_negative_pct": round(100 * float((t["alpha_ann"] < 0).mean()), 1),
        "raw_reject_pct": round(100 * float((t["p"] < ALPHA).mean()), 2),
        "bh_reject_n": int(t["bh"].sum()),
        "bh_reject_n_positive_alpha": int((t["bh"] & (t["alpha_ann"] > 0)).sum()),
        "mean_alpha_delisted_pct": round(100 * float(g.get(True, np.nan)), 2),
        "mean_alpha_active_pct": round(100 * float(g.get(False, np.nan)), 2),
        "mean_alpha_by_liquidity_q_pct": {int(k): round(100 * float(v), 2) for k, v in q.items()},
    }


def main() -> None:
    rets, uni = load_returns(True)
    liq = pd.read_csv(OUT / "tw_liquidity_labels.csv", dtype={"stock_id": str})
    R = np.expm1(rets)
    M = np.expm1(load_market()).rename("mkt")
    fac = np.expm1(pd.read_parquet(OUT.parent / "data/tw/ff3_tw.parquet"))
    F1 = M.to_frame()
    F3 = pd.concat([M, fac], axis=1, join="inner").dropna()
    R3 = R[R.index >= F3.index.min()]
    out = {"note": "alpha 為年化百分比；rf 為常數情境；stock-year 等權平均"}
    # 先前（對數報酬、rf=0）的對照
    old_c = pd.read_csv(OUT / "tw_alpha_stock_year_full.csv", dtype={"stock_id": str})
    old_f = pd.read_csv(OUT / "tw_alpha_stock_year_ff3.csv", dtype={"stock_id": str})
    out["previous_log_rf0"] = {
        "CAPM": {"mean_alpha_pct": round(100 * float(old_c["alpha_ann"].mean()), 2), "median_alpha_pct": round(100 * float(old_c["alpha_ann"].median()), 2),
                 "share_negative_pct": round(100 * float((old_c["alpha_ann"] < 0).mean()), 1), "n_tests": int(len(old_c))},
        "FF3": {"mean_alpha_pct": round(100 * float(old_f["alpha_ann"].mean()), 2), "median_alpha_pct": round(100 * float(old_f["alpha_ann"].median()), 2),
                "share_negative_pct": round(100 * float((old_f["alpha_ann"] < 0).mean()), 1), "n_tests": int(len(old_f))},
    }
    for rf in (0.0, 0.01, 0.02):
        out[f"arith_rf{int(rf*100)}pct"] = {
            "CAPM": summ(run(R, F1, rf), uni, liq),
            "FF3": summ(run(R3, F3, rf), uni, liq),
        }
        print("done rf", rf, flush=True)
    (OUT / "tw_summary_alpha_arith.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
