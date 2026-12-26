"""滾動效率檢定：Variance Ratio（Lo-MacKinlay 異質變異穩健版）與 lag-1 自相關。

參數事前凍結（不要看完結果再調）：
  WINDOW=250、Q_LIST=(2,5,10)、ALPHA=0.05、FDR 用 Benjamini-Hochberg
負對照：對去均值報酬做隨機正負號翻轉（保留 |r| 路徑與波動叢聚，只破壞方向可預測性），步長與主分析相同（1），確認假陽性率約等於 5%。
  （2026-12-20：原本用整體隨機排列，會連波動叢聚一起打散，而主分析的穩健統計量正是針對波動叢聚；且步長 5 與主分析不同，不是匹配的虛無。）
註：滾動視窗彼此重疊，顯著點會連成一片，並不代表有那麼多獨立證據。
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from fetch import load_all

WINDOW = 250
Q_LIST = (2, 5, 10)
ALPHA = 0.05
N_SHUFFLE = 20
SHUFFLE_STEP = 1
SEED = 42
EVENTS = {"2000-03": "2000-03-10", "2008-09": "2008-09-15", "2020-03": "2020-03-16"}
OUT = Path(__file__).parent / "output"


def vr_robust_z(r: np.ndarray, q: int) -> float:
    """Lo-MacKinlay (1988) 異質變異穩健的 VR z* 統計量。"""
    n = len(r)
    d = r - r.mean()
    sa2 = np.sum(d**2) / (n - 1)
    c = np.concatenate([[0.0], np.cumsum(r)])
    s = c[q:] - c[:-q]
    m = q * (n - q + 1) * (1 - q / n)
    sc2 = np.sum((s - q * r.mean()) ** 2) / m
    vr = sc2 / sa2
    d2 = d**2
    denom = np.sum(d2) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = np.sum(d2[j:] * d2[:-j]) / denom
        theta += (2 * (q - j) / q) ** 2 * delta
    return (vr - 1) / np.sqrt(theta)


def ac1_robust_z(r: np.ndarray) -> float:
    """lag-1 自相關的異質變異穩健 z 統計量。"""
    d = r - r.mean()
    num = np.sum(d[1:] * d[:-1])
    den = np.sqrt(np.sum(d[1:] ** 2 * d[:-1] ** 2))
    return num / den


def rolling_stats(r: np.ndarray, step: int = 1) -> pd.DataFrame:
    idx = list(range(WINDOW, len(r) + 1, step))
    rows = []
    for end in idx:
        w = r[end - WINDOW : end]
        row = {f"vr{q}": vr_robust_z(w, q) for q in Q_LIST}
        row["ac1"] = ac1_robust_z(w)
        rows.append(row)
    return pd.DataFrame(rows, index=idx)


def bh_reject(p: np.ndarray, alpha: float) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, n + 1) / n)
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    rej = np.zeros(n, dtype=bool)
    rej[order[:k]] = True
    return rej


def analyse(name: str, df: pd.DataFrame, rng: np.random.Generator) -> dict:
    r = df["ret"].to_numpy()
    st = rolling_stats(r)
    st.index = df.index[st.index - 1]  # 視窗最後一天的日期
    summary = {"market": name, "n_windows": len(st), "start": str(df.index[0].date()), "end": str(df.index[-1].date())}

    # 負對照：打亂報酬後的假陽性率
    crit = stats.norm.ppf(1 - ALPHA / 2)
    ctrl = {c: [] for c in st.columns}
    for _ in range(N_SHUFFLE):
        sh = rolling_stats((r - r.mean()) * rng.choice([-1.0, 1.0], size=len(r)), step=SHUFFLE_STEP)
        for c in st.columns:
            ctrl[c].append(float((sh[c].abs() > crit).mean()))

    for c in st.columns:
        p = 2 * (1 - stats.norm.cdf(st[c].abs().to_numpy()))
        raw = p < ALPHA
        fdr = bh_reject(p, ALPHA)
        summary[c] = {
            "raw_reject_pct": round(100 * float(raw.mean()), 2),
            "fdr_reject_pct": round(100 * float(fdr.mean()), 2),
            "null_control_reject_pct": round(100 * float(np.mean(ctrl[c])), 2),
        }
        st[f"{c}_sig"] = fdr
    st.to_csv(OUT / f"rolling_{name}.csv")
    plot(name, st)
    return summary


def plot(name: str, st: pd.DataFrame) -> None:
    cols = [f"vr{q}" for q in Q_LIST] + ["ac1"]
    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 9), sharex=True)
    crit = stats.norm.ppf(1 - ALPHA / 2)
    for ax, c in zip(axes, cols):
        ax.plot(st.index, st[c], lw=0.8, color="#1f4e79")
        ax.axhline(crit, color="gray", ls="--", lw=0.6)
        ax.axhline(-crit, color="gray", ls="--", lw=0.6)
        sig = st[f"{c}_sig"]
        ax.fill_between(st.index, st[c].min(), st[c].max(), where=sig, color="#d62728", alpha=0.15, step="mid")
        for label, d in EVENTS.items():
            ax.axvline(pd.Timestamp(d), color="black", lw=0.6, alpha=0.5)
        ax.set_ylabel(c + " z")
    for label, d in EVENTS.items():
        axes[0].text(pd.Timestamp(d), axes[0].get_ylim()[1], label, fontsize=7, va="bottom")
    axes[0].set_title(f"{name}: rolling robust z (red = significant after BH-FDR; lines = known events)")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    results = [analyse(n, d, rng) for n, d in load_all().items()]
    params = {"WINDOW": WINDOW, "Q_LIST": Q_LIST, "ALPHA": ALPHA, "N_SHUFFLE": N_SHUFFLE, "SHUFFLE_STEP": SHUFFLE_STEP, "null": "sign-flip of demeaned returns", "SEED": SEED}
    (OUT / "summary.json").write_text(json.dumps({"params": params, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"params": params, "results": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
