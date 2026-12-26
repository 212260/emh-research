"""第二版 B：事前定義的波動狀態下，日報酬的 lag-1 可預測性。

狀態定義（事前凍結，不看結果調整）：
  前一日的 60 日已實現波動 > 「截至前一日的歷史資料」的 2/3 分位數 → 高波動狀態
  （用 expanding 分位數並整體位移一日，沒有前視）
主要檢定每個市場只有一個：高波動狀態與其他狀態的 AR(1) 係數差（交互項，HC1 標準誤）。
三個市場，主要檢定用 Bonferroni（0.05/3）。另外分樣本內（1990-2008）與樣本外（2009 起）報告。
負對照：把報酬隨機打亂 N 次，交互項檢定的假陽性率應接近 5%。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fetch import load_all
from ff import load

VOL_WIN = 60
Q = 2 / 3
ALPHA = 0.05
SPLIT = "2009-01-01"
N_SIM = 200
SEED = 42
OUT = Path(__file__).parent / "output"


def regime_flags(r: pd.Series) -> pd.Series:
    vol = r.rolling(VOL_WIN).std()
    thr = vol.expanding(min_periods=500).quantile(Q)
    # 門檻或波動尚未定義的日子必須保持 NaN（比較運算遇 NaN 會變 False，會被誤當低波動）
    flag = (vol > thr).where(thr.notna() & vol.notna())
    return flag.shift(1)  # 以 t-1 日資訊決定 t 日狀態


def interaction(r: pd.Series, high: pd.Series) -> dict:
    df = pd.DataFrame({"r": r, "lag": r.shift(1), "H": high}).dropna()
    df["H"] = df["H"].astype(float)
    df["HL"] = df["H"] * df["lag"]
    X = sm.add_constant(df[["lag", "H", "HL"]])
    res = sm.OLS(df["r"], X).fit(cov_type="HC1")
    return {
        "n": int(len(df)),
        "ar1_low_vol": float(res.params["lag"]),
        "ar1_high_vol_minus_low": float(res.params["HL"]),
        "t": float(res.tvalues["HL"]),
        "p": float(res.pvalues["HL"]),
    }


def series_set() -> dict[str, pd.Series]:
    out = {n: d["ret"] for n, d in load_all().items()}
    ff = load("ff3")
    mkt = np.log1p(ff["Mkt-RF"] + ff["RF"])
    out["US_FF_mkt"] = mkt.loc["1990-01-01":]
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    results = {}
    for name, r in series_set().items():
        r = r.dropna()
        high = regime_flags(r)
        full = interaction(r, high)
        ins = interaction(r.loc[: pd.Timestamp(SPLIT) - pd.Timedelta(days=1)], high)
        oos = interaction(r.loc[SPLIT:], high)
        pv = []
        arr = r.to_numpy()
        for _ in range(N_SIM):
            # 隨機正負號翻轉：保留 |r|（波動聚集與狀態標記完全不變），只破壞報酬方向的可預測性
            sh = pd.Series(arr * rng.choice([-1.0, 1.0], size=len(arr)), index=r.index)
            pv.append(interaction(sh, high)["p"])
        results[name] = {
            "full": full,
            "in_sample": ins,
            "out_of_sample": oos,
            "high_vol_share_pct": round(100 * float(high.dropna().mean()), 1),
            "null_control_reject_pct": round(100 * float(np.mean(np.array(pv) < ALPHA)), 2),
            # GSPC 與 US_FF_mkt 是同一個市場，獨立檢定只有 2 個（美國、台灣）
            "bonferroni_significant_2tests": bool(full["p"] < ALPHA / 2),
        }
    (OUT / "regime_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
