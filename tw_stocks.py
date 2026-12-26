"""台股個股：(A) 逐股逐年 CAPM alpha；(B) 個股自身高波動狀態下的 AR(1) 反轉。

事前凍結（寫在看結果之前）：
  A：以含股利的加權報酬指數為市場、無風險利率（2026-12-20 起：算術報酬、常數 rf=1%；舊版為對數報酬、rf=0）、每股每曆年一個視窗（至少 150 個觀測）、
     HAC lag=5、use_t=True、BH-FDR 跨全部「股票×年」檢定、alpha=0.05
  B：狀態 = 個股自身 60 日波動 > 其「截至前一日」歷史 2/3 分位數（expanding，最少 500 筆），
     主要檢定 = 全部股票合併、交互項、依日期分群的標準誤（處理橫斷面相關）
  樣本外：2015 起（子樣本一致性檢查，不是真正的樣本外，因假說來自先前的美股／指數結果）
註：股票池是隨機抽樣的 100 檔（含下市股），不是全市場；無風險利率設 0 會讓 alpha 平均偏高約 1%/年。
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from efficiency import bh_reject
from fetch_tw import load_market, load_returns
from tw_alpha_arith import run as alpha_run

ALPHA = 0.05
MIN_OBS_YEAR = 150
LAGS = 5
VOL_WIN, Q, MIN_HIST = 60, 2 / 3, 500
SPLIT = "2015-01-01"
N_SIM_A, N_SIM_B = 20, 150
SEED = 42
RF = 0.01  # Part A 主規格：算術報酬、扣常數 rf=1%（2026-12-20 起；舊版對數報酬、rf=0 保留為 legacy_log_rf0）
OUT = Path(__file__).parent / "output"
FULL = "full" in sys.argv  # python tw_stocks.py full：用全市場股票池
if FULL:
    N_SIM_A, N_SIM_B = 5, 30  # 全市場資料量大，負對照次數降低（估計誤差較大，解讀時留意）
SUF = "_full" if FULL else ""


def ols_alpha(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    res = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS}, use_t=True)
    return float(res.params[0]), float(res.pvalues[0])


def stock_year_alpha(rets: pd.DataFrame, mkt: pd.Series) -> pd.DataFrame:
    rows = []
    for sid in rets.columns:
        d = pd.concat([rets[sid], mkt], axis=1, join="inner").dropna()
        d.columns = ["r", "m"]
        for yr, g in d.groupby(d.index.year):
            if len(g) >= MIN_OBS_YEAR:
                a, p = ols_alpha(g["r"].to_numpy(), g["m"].to_numpy())
                rows.append({"stock_id": sid, "year": int(yr), "alpha_ann": a * 252, "p": p})
    return pd.DataFrame(rows)


def part_a(rets: pd.DataFrame, uni: pd.DataFrame, mkt: pd.Series, rng: np.random.Generator) -> dict:
    # 舊規格（對數報酬、rf=0）：只為保留對照與下游舊檔，主結果用算術版
    old = stock_year_alpha(rets, mkt)
    old["raw"] = old["p"] < ALPHA
    old["bh"] = bh_reject(old["p"].to_numpy(), ALPHA)
    old = old.merge(uni[["stock_id", "delisted"]], on="stock_id")
    old.to_csv(OUT / f"tw_alpha_stock_year{SUF}.csv", index=False)

    R, M = np.expm1(rets), np.expm1(mkt).rename("mkt")
    res = alpha_run(R, M.to_frame(), RF)
    res["raw"] = res["p"] < ALPHA
    res["bh"] = bh_reject(res["p"].to_numpy(), ALPHA)
    res = res.merge(uni[["stock_id", "delisted"]], on="stock_id")
    res.to_csv(OUT / f"tw_alpha_stock_year{SUF}_arith.csv", index=False)
    k, n = int(res["raw"].sum()), len(res)
    out = {
        "basis": f"arithmetic returns, constant rf={RF:.0%}",
        "n_tests": n,
        "raw_reject_pct": round(100 * k / n, 2),
        "binom_p_vs_5pct": round(float(stats.binomtest(k, n, ALPHA).pvalue), 3),
        "bh_reject_n": int(res["bh"].sum()),
        "mean_alpha_ann_pct": round(100 * float(res["alpha_ann"].mean()), 2),
        "median_alpha_ann_pct": round(100 * float(res["alpha_ann"].median()), 2),
        "legacy_log_rf0": {
            "note": "舊規格（對數報酬、rf=0），含波動拖累，僅供對照",
            "n_tests": int(len(old)), "raw_reject_pct": round(100 * float(old["raw"].mean()), 2), "bh_reject_n": int(old["bh"].sum()),
            "mean_alpha_ann_pct": round(100 * float(old["alpha_ann"].mean()), 2), "median_alpha_ann_pct": round(100 * float(old["alpha_ann"].median()), 2),
        },
    }
    # 存活者偏誤示範：已下市股 vs 現役股的平均 alpha（描述性，未做分群校正）
    g = res.groupby("delisted")["alpha_ann"]
    t = stats.ttest_ind(res[res.delisted]["alpha_ann"], res[~res.delisted]["alpha_ann"], equal_var=False)
    out["survivorship"] = {
        "mean_alpha_ann_pct_delisted": round(100 * float(g.mean().get(True, np.nan)), 2),
        "mean_alpha_ann_pct_active": round(100 * float(g.mean().get(False, np.nan)), 2),
        "welch_p_descriptive": round(float(t.pvalue), 3),
    }
    # 負對照（算術超額報酬）：各股保留 beta、alpha=0、殘差隨機打亂
    fits = {}
    for sid in R.columns:
        d = pd.concat([(R[sid] - RF / 252).rename("r"), (M - RF / 252).rename("m")], axis=1, join="inner").dropna()
        f = sm.OLS(d["r"], sm.add_constant(d["m"])).fit()
        fits[sid] = (d, float(f.params["m"]), f.resid.to_numpy())
    rates = []
    for _ in range(N_SIM_A):
        sims = {}
        for sid, (d, b, e) in fits.items():
            sims[sid] = pd.Series(b * d["m"].to_numpy() + rng.permutation(e) + RF / 252, index=d.index)  # 加回 rf，alpha_run 會再扣
        sa = alpha_run(pd.DataFrame(sims), M.to_frame(), RF)
        rates.append(float((sa["p"] < ALPHA).mean()))
    out["null_control_reject_pct"] = round(100 * float(np.mean(rates)), 2)
    out["alpha_dispersion_ann_pct"] = round(100 * float(res["alpha_ann"].std()), 1)
    return out


def own_vol_flag(r: pd.Series) -> pd.Series:
    vol = r.rolling(VOL_WIN, min_periods=50).std()
    thr = vol.expanding(min_periods=MIN_HIST).quantile(Q)
    return (vol > thr).where(thr.notna() & vol.notna()).shift(1)


def panel(rets: pd.DataFrame, clip: bool = False, mask: pd.Series | None = None, since: str | None = None) -> pd.DataFrame:
    parts = []
    for sid in rets.columns:
        r = rets[sid].dropna()
        if len(r) < MIN_HIST + 250:
            continue
        flag = own_vol_flag(r)
        y = r.clip(r.quantile(0.01), r.quantile(0.99)) if clip else r
        # lag = 「前一個市場交易日」的報酬：先對齊完整交易日曆再位移。
        # 前一日沒成交、或前一日報酬因可疑（|r|>25%）被剔除時，lag 為 NaN，該觀測被剔除（不再跨日取較早的報酬）。
        lag = y.reindex(rets.index).shift(1).reindex(y.index)
        d = pd.DataFrame({"r": y, "lag": lag, "H": flag})
        d["stock_id"] = sid
        parts.append(d.dropna())
    df = pd.concat(parts)
    if mask is not None:
        df = df[mask.reindex(df.index).fillna(True).to_numpy()]
    if since:
        df = df[df.index >= since]
    df["H"] = df["H"].astype(float)
    df["HL"] = df["H"] * df["lag"]
    return df


def pooled(df: pd.DataFrame) -> dict:
    codes = pd.factorize(df.index)[0]
    res = sm.OLS(df["r"], sm.add_constant(df[["lag", "H", "HL"]])).fit(cov_type="cluster", cov_kwds={"groups": codes})
    return {"coef": round(float(res.params["HL"]), 4), "t": round(float(res.tvalues["HL"]), 2), "p": round(float(res.pvalues["HL"]), 4), "n": int(len(df))}


def per_stock(df: pd.DataFrame) -> dict:
    rows = []
    for sid, g in df.groupby("stock_id"):
        if len(g) < 1000:
            continue
        if g["H"].nunique() < 2 or (g["HL"] != 0).sum() < 2:
            continue  # 該股從未進入高波動狀態（H 恆為 0）：交互項無法估計，設計矩陣奇異（2026-12-20：全市場只有 8705 一檔）
        res = sm.OLS(g["r"], sm.add_constant(g[["lag", "H", "HL"]])).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS}, use_t=True)
        rows.append({"stock_id": sid, "coef": float(res.params["HL"]), "p": float(res.pvalues["HL"])})
    s = pd.DataFrame(rows)
    s["bh"] = bh_reject(s["p"].to_numpy(), ALPHA)
    s.to_csv(OUT / f"tw_regime_per_stock{SUF}.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(s["coef"], bins=25, color="#1f4e79")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title("Per-stock high-vol minus low-vol AR(1) coefficient")
    fig.tight_layout()
    fig.savefig(OUT / f"tw_regime_coef_hist{SUF}.png", dpi=130)
    plt.close(fig)
    return {
        "n_stocks": int(len(s)),
        "share_negative_pct": round(100 * float((s["coef"] < 0).mean()), 1),
        "share_p_lt_005_pct": round(100 * float((s["p"] < ALPHA).mean()), 1),
        "bh_reject_n": int(s["bh"].sum()),
        "median_coef": round(float(s["coef"].median()), 4),
    }


def part_b(rets: pd.DataFrame, rng: np.random.Generator) -> dict:
    base = panel(rets)
    out = {"primary_pooled": pooled(base), "per_stock": per_stock(base)}
    mask = pd.Series(True, index=rets.index)
    for a, b in [("2008-09-01", "2009-06-30"), ("2020-02-15", "2020-12-31")]:
        mask.loc[a:b] = False
    out["robust"] = {
        "winsorized_1_99": pooled(panel(rets, clip=True)),
        "excl_2008_2020_crises": pooled(panel(rets, mask=mask)),
        "subsample_before_2015": pooled(base[base.index < SPLIT]),
        "subsample_from_2015": pooled(base[base.index >= SPLIT]),
    }
    # 負對照：各股報酬隨機正負號翻轉（保留 |r|，狀態標記不變），重跑合併檢定
    ps = []
    groups = list(base.groupby("stock_id"))
    for _ in range(N_SIM_B):
        # 翻轉後需重建 lag（逐檔），狀態 H 不變
        parts = []
        for sid, g in groups:
            r = g["r"] * rng.choice([-1.0, 1.0], size=len(g))
            # 只保留「前一列就是前一個交易日」的觀測（原始 lag 等於前一列的 r），其餘不能用列位移重建 lag
            ok = np.isclose(g["r"].shift(1).to_numpy(), g["lag"].to_numpy(), atol=1e-12, rtol=1e-6)
            parts.append(pd.DataFrame({"r": r, "lag": r.shift(1), "H": g["H"], "stock_id": sid})[ok].dropna())
        s = pd.concat(parts)
        s["HL"] = s["H"] * s["lag"]
        ps.append(pooled(s)["p"])
    out["null_control_reject_pct"] = round(100 * float((np.array(ps) < ALPHA).mean()), 1)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    rets, uni = load_returns(FULL)
    mkt = load_market()
    corr = float(pd.concat([rets.mean(axis=1), mkt], axis=1, join="inner").corr().iloc[0, 1])
    summary = {
        "universe": {
            "n_stocks": int(rets.shape[1]),
            "n_delisted": int(uni["delisted"].sum()),
            "suspicious_returns_dropped": int(uni["n_bad_ret"].sum()),
            "corr_equal_weight_vs_taiex_tr": round(corr, 3),
        },
        "A_capm_alpha": part_a(rets, uni, mkt, rng),
        "B_own_vol_reversal": part_b(rets, rng),
    }
    (OUT / f"tw_summary{SUF}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
