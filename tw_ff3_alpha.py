"""台股全市場：逐股逐年 FF3（市場+自建 SMB/HML）alpha，並與 CAPM 對照。

規格與 tw_stocks.py Part A 一致（每曆年一個視窗、至少 150 筆、HAC lag 5、use_t、BH-FDR）；2026-12-20 起改用算術報酬、扣常數 rf=1%（舊版對數報酬、rf=0 已保留於 legacy_log_rf0 對照），
只多了 SMB、HML 兩個因子；因子取 2006-07 之後，所以只比較 2006 以後的股票年。
負對照：各股保留 FF3 係數、alpha=0、殘差隨機打亂（FF3 才是這份資料的合法虛無）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from efficiency import bh_reject
from fetch_tw import load_market, load_returns
from tw_alpha_arith import run as alpha_run

ALPHA, MIN_OBS, LAGS, N_SIM, SEED, RF = 0.05, 150, 5, 5, 42, 0.01
OUT = Path(__file__).parent / "output"


def run(rets: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """算術報酬、扣常數 rf（見 tw_alpha_arith.run）；rets、X 皆須已是算術報酬。"""
    return alpha_run(rets, X, RF)


def main() -> None:
    rets, uni = load_returns(True)
    rets = np.expm1(rets)  # 主規格改用算術報酬（2026-12-20；原為對數報酬、rf=0，含波動拖累）
    mkt = np.expm1(load_market()).rename("mkt")
    fac = np.expm1(pd.read_parquet(OUT.parent / "data/tw/ff3_tw.parquet"))  # SMB/HML 以 exp(f)-1 近似還原
    X = pd.concat([mkt, fac], axis=1, join="inner").dropna()
    rets = rets[rets.index >= X.index.min()]

    ff = run(rets, X)
    ff["raw"] = ff["p"] < ALPHA
    ff["bh"] = bh_reject(ff["p"].to_numpy(), ALPHA)
    ff = ff.merge(uni[["stock_id", "delisted"]], on="stock_id")
    ff.to_csv(OUT / "tw_alpha_stock_year_ff3_arith.csv", index=False)  # 舊的對數版 tw_alpha_stock_year_ff3.csv 保留作對照

    capm = alpha_run(rets, X[["mkt"]], RF).merge(ff[["stock_id", "year"]], on=["stock_id", "year"])  # 同一批股票年的 CAPM（算術）
    k, n = int(ff["raw"].sum()), len(ff)
    g = ff.groupby("delisted")["alpha_ann"].mean()
    m = capm.merge(ff, on=["stock_id", "year"], suffixes=("_capm", "_ff3"))
    old = pd.read_csv(OUT / "tw_alpha_stock_year_ff3.csv", dtype={"stock_id": str})
    out = {
        "basis": f"arithmetic returns, constant rf={RF:.0%}; SMB/HML via exp(f)-1",
        "n_tests": n,
        "ff3_raw_reject_pct": round(100 * k / n, 2),
        "ff3_binom_p_vs_5pct": round(float(stats.binomtest(k, n, ALPHA).pvalue), 3),
        "ff3_bh_reject_n": int(ff["bh"].sum()),
        "ff3_bh_reject_n_positive_alpha": int((ff["bh"] & (ff["alpha_ann"] > 0)).sum()),
        "ff3_bh_reject_by_year": {int(a): int(b) for a, b in ff[ff["bh"]].groupby("year").size().items()},
        "ff3_mean_alpha_ann_pct": round(100 * float(ff["alpha_ann"].mean()), 2),
        "ff3_median_alpha_ann_pct": round(100 * float(ff["alpha_ann"].median()), 2),
        "ff3_share_negative_alpha_pct": round(100 * float((ff["alpha_ann"] < 0).mean()), 1),
        "ff3_mean_alpha_delisted_pct": round(100 * float(g.get(True, np.nan)), 2),
        "ff3_mean_alpha_active_pct": round(100 * float(g.get(False, np.nan)), 2),
        "same_sample_capm": {
            "n": int(len(capm)),
            "raw_reject_pct": round(100 * float((capm["p"] < ALPHA).mean()), 2),
            "mean_alpha_ann_pct": round(100 * float(capm["alpha_ann"].mean()), 2),
            "share_negative_pct": round(100 * float((capm["alpha_ann"] < 0).mean()), 1),
        },
        "alpha_corr_capm_vs_ff3": round(float(m["alpha_ann_capm"].corr(m["alpha_ann_ff3"])), 3),
        "legacy_log_rf0": {"note": "舊規格（對數報酬、rf=0），含波動拖累，僅供對照",
                           "mean_alpha_ann_pct": round(100 * float(old["alpha_ann"].mean()), 2), "median_alpha_ann_pct": round(100 * float(old["alpha_ann"].median()), 2),
                           "bh_reject_n": int(old["bh"].sum()), "raw_reject_pct": round(100 * float(old["raw"].mean()), 2)},
    }
    # 負對照（算術超額報酬；各股保留 FF3 係數、alpha=0、殘差隨機打亂）
    rng = np.random.default_rng(SEED)
    fits = {}
    Xe = X.copy()
    Xe["mkt"] = Xe["mkt"] - RF / 252
    for sid in rets.columns:
        d = pd.concat([(rets[sid] - RF / 252).rename("r"), Xe], axis=1, join="inner").dropna()
        if len(d) < MIN_OBS:
            continue
        f = sm.OLS(d["r"], sm.add_constant(d[X.columns])).fit()
        fits[sid] = (d, f.params[X.columns].to_numpy(), f.resid.to_numpy())
    rates = []
    for _ in range(N_SIM):
        # 模擬序列為超額報酬，加回 rf 後交給 run（run 會再扣一次）
        sims = {sid: pd.Series(d[X.columns].to_numpy() @ b + rng.permutation(e) + RF / 252, index=d.index) for sid, (d, b, e) in fits.items()}
        s = run(pd.DataFrame(sims), X)
        rates.append(float((s["p"] < ALPHA).mean()))
    out["null_control_reject_pct"] = round(100 * float(np.mean(rates)), 2)
    (OUT / "tw_summary_ff3.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
