"""第二版 A：10 產業投組的 CAPM／FF3 alpha（不重疊年度視窗）。

為什麼不重疊：滾動視窗彼此重疊，檢定不獨立；改用 252 日不重疊視窗，BH-FDR 才較站得住腳。
參數事前凍結：WINDOW=252、HAC lag=5、ALPHA=0.05、樣本 1990 起；樣本內 1990-2008、樣本外 2009 起。
聯合假設：同一視窗 CAPM 顯著而 FF3 不顯著，代表「異常」可能只是模型漏了因子。
負對照：保留各產業全樣本 FF3 beta、alpha 設為 0、殘差隨機打亂，假陽性率應接近 5%。
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ff import load
from efficiency import bh_reject

WINDOW = 252
LAGS = 5
ALPHA = 0.05
START = "1990-01-01"
SPLIT = "2009-01-01"
N_SIM = 20
SEED = 42
OUT = Path(__file__).parent / "output"
MODELS = {"CAPM": ["Mkt-RF"], "FF3": ["Mkt-RF", "SMB", "HML"]}


def alpha_t(y: np.ndarray, f: np.ndarray) -> tuple[float, float, float]:
    res = sm.OLS(y, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS}, use_t=True)
    return float(res.params[0]), float(res.pvalues[0]), float(res.bse[0])


def run_windows(y_all: pd.DataFrame, fac: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(fac)
    for s in range(0, n - WINDOW + 1, WINDOW):
        sl = slice(s, s + WINDOW)
        date = fac.index[s + WINDOW - 1]
        for ind in y_all.columns:
            y = y_all[ind].to_numpy()[sl]
            for m, cols in MODELS.items():
                a, p, se = alpha_t(y, fac[cols].to_numpy()[sl])
                rows.append({"date": date, "industry": ind, "model": m, "alpha_ann": a * 252, "se_ann": se * 252, "p": p})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fac = load("ff3")
    ind = load("ind10")
    d = fac.join(ind, how="inner").loc[START:].dropna()
    fac = d[["Mkt-RF", "SMB", "HML", "RF"]]
    y = d[ind.columns].sub(d["RF"], axis=0)

    res = run_windows(y, fac)
    res["bh"] = False
    for m in MODELS:
        mask = res["model"] == m
        res.loc[mask, "bh"] = bh_reject(res.loc[mask, "p"].to_numpy(), ALPHA)
    res["raw"] = res["p"] < ALPHA
    res["period"] = np.where(res["date"] < pd.Timestamp(SPLIT), "in_sample", "out_of_sample")
    res.to_csv(OUT / "alpha_windows.csv", index=False)

    summary = {}
    for m in MODELS:
        r = res[res["model"] == m]
        summary[m] = {
            "n_tests": int(len(r)),
            "raw_reject_pct": round(100 * r["raw"].mean(), 2),
            "bh_reject_n": int(r["bh"].sum()),
            "raw_in_sample_pct": round(100 * r[r.period == "in_sample"]["raw"].mean(), 2),
            "raw_out_of_sample_pct": round(100 * r[r.period == "out_of_sample"]["raw"].mean(), 2),
        }
    piv = res.pivot_table(index=["date", "industry"], columns="model", values="raw")
    capm_only = int(((piv["CAPM"] == True) & (piv["FF3"] == False)).sum())  # noqa: E712
    both = int(((piv["CAPM"] == True) & (piv["FF3"] == True)).sum())
    summary["capm_sig_but_ff3_not"] = capm_only
    summary["capm_sig_and_ff3_sig"] = both
    summary["capm_to_ff3_flip_share_pct"] = round(100 * capm_only / max(capm_only + both, 1), 1)

    # 二項檢定：原始顯著率是否顯著高於名目 5%（360 個檢定彼此相關，僅供參考）
    for m in MODELS:
        r = res[res["model"] == m]
        summary[m]["binom_p_vs_5pct"] = round(float(stats.binomtest(int(r["raw"].sum()), len(r), ALPHA).pvalue), 3)

    # 檢定力：單一產業單一年度視窗的 alpha 標準誤，與約 80% 檢定力能偵測的最小年化 alpha（≈2.8×SE）
    ff3_se = res[res.model == "FF3"]["se_ann"]
    summary["power"] = {
        "median_se_ann_pct": round(100 * float(ff3_se.median()), 2),
        "min_detectable_alpha_ann_pct_80power": round(100 * 2.8 * float(ff3_se.median()), 2),
    }

    # 負對照
    rng = np.random.default_rng(SEED)
    fits = {}
    for c in y.columns:
        X = sm.add_constant(fac[MODELS["FF3"]].to_numpy())
        r = sm.OLS(y[c].to_numpy(), X).fit()
        fits[c] = (r.params[1:], r.resid)
    null_rates = {m: [] for m in MODELS}
    null_flip = {"capm_only": 0, "both": 0}
    f3 = fac[MODELS["FF3"]].to_numpy()
    for _ in range(N_SIM):
        sim = pd.DataFrame({c: f3 @ b + rng.permutation(e) for c, (b, e) in fits.items()}, index=y.index)
        rs = run_windows(sim, fac)
        for m in MODELS:
            null_rates[m].append(float((rs[rs.model == m]["p"] < ALPHA).mean()))
        pv = rs.assign(raw=rs["p"] < ALPHA).pivot_table(index=["date", "industry"], columns="model", values="raw")
        null_flip["capm_only"] += int(((pv["CAPM"] == True) & (pv["FF3"] == False)).sum())  # noqa: E712
        null_flip["both"] += int(((pv["CAPM"] == True) & (pv["FF3"] == True)).sum())  # noqa: E712
    # 此虛無下「FF3 為真且 alpha=0」，只有 FF3 的假陽性率是有效的大小檢查；
    # CAPM 漏了 SMB/HML，期望 alpha 不為 0，其拒絕率偏高屬預期，不能當作大小檢查。
    summary["null_control_reject_pct"] = {
        "FF3_valid_size_check": round(100 * float(np.mean(null_rates["FF3"])), 2),
        "CAPM_misspecified_not_a_size_check": round(100 * float(np.mean(null_rates["CAPM"])), 2),
    }
    tot = max(null_flip["capm_only"] + null_flip["both"], 1)
    # 虛無（真實 alpha=0）下，CAPM 顯著的檢定換成 FF3 後消失的比例，當作「9/24」的比較基準
    summary["null_capm_to_ff3_flip_share_pct_if_ff3_true"] = round(100 * null_flip["capm_only"] / tot, 1)

    # 熱圖：FF3 alpha（年化），打 * 表示 BH 校正後顯著
    ff3 = res[res.model == "FF3"]
    heat = ff3.pivot(index="industry", columns="date", values="alpha_ann") * 100
    fig, ax = plt.subplots(figsize=(13, 4.5))
    im = ax.imshow(heat.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-15, vmax=15)
    ax.set_yticks(range(len(heat.index)), heat.index)
    ax.set_xticks(range(len(heat.columns))[::3], [c.year for c in heat.columns][::3])
    sig = ff3.pivot(index="industry", columns="date", values="bh")
    for i in range(sig.shape[0]):
        for j in range(sig.shape[1]):
            if sig.iloc[i, j]:
                ax.text(j, i, "*", ha="center", va="center")
    fig.colorbar(im, label="FF3 alpha (% / yr)")
    ax.set_title("10 industries, non-overlapping 252-day FF3 alpha (* = significant after BH-FDR)")
    fig.tight_layout()
    fig.savefig(OUT / "alpha_ff3_heatmap.png", dpi=130)
    plt.close(fig)

    import json

    (OUT / "alpha_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
