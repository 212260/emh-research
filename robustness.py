"""第三版：針對「高波動狀態下的反轉」做穩健性與經濟顯著性檢查（回應委員會批判）。

檢查項目：
  1. 規格曲線：波動視窗 {20,60,120} × 分位數 {0.5,0.67,0.8}，所有組合都報告，檢定家族涵蓋全部
  2. HAC 標準誤（lag=10）取代 HC1
  3. 極端日穩健性：報酬縮尾（1%/99%）、剔除 2008-09~2009-06 與 2020-02~2020-12
  4. 逐年代拆解，看是否由少數危機撐起
  5. GARCH(1,1)-t 虛無：有波動聚集、無 AR 的資料，檢查大小是否正確
  6. 跨市場複製：日經、富時、德國 DAX（假說形成於美股，凍結主規格 60 日／0.67）
  7. 經濟顯著性：高波動日反轉策略，含單邊成本 0~10bp
結論措辭：只能說「統計上的偏離」；是否為無效率要看扣成本與風險補償後是否仍有超額報酬。
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model

from fetch import fetch_one
from ff import load
from regime import VOL_WIN, Q

OUT = Path(__file__).parent / "output"
WINS = (20, 60, 120)
QS = (0.5, 2 / 3, 0.8)
HAC_LAGS = 10
SEED = 42
N_GARCH = 200
MARKETS = {"GSPC": "^GSPC", "TWII": "^TWII", "N225": "^N225", "FTSE": "^FTSE", "GDAXI": "^GDAXI"}
CRISES = [("2008-09-01", "2009-06-30"), ("2020-02-15", "2020-12-31")]


def flags(r: pd.Series, win: int, q: float) -> pd.Series:
    vol = r.rolling(win).std()
    thr = vol.expanding(min_periods=500).quantile(q)
    return (vol > thr).where(thr.notna() & vol.notna()).shift(1)


def inter(r: pd.Series, high: pd.Series, mask: pd.Series | None = None, y: pd.Series | None = None) -> dict:
    """AR(1) 在高波動狀態下的差異（交互項），HAC 標準誤。y 可為縮尾後的報酬，狀態與 lag 仍用原始。"""
    df = pd.DataFrame({"r": (y if y is not None else r), "lag": (y if y is not None else r).shift(1), "H": high})
    if mask is not None:
        df = df[mask.reindex(df.index).fillna(True)]
    df = df.dropna()
    df["H"] = df["H"].astype(float)
    df["HL"] = df["H"] * df["lag"]
    res = sm.OLS(df["r"], sm.add_constant(df[["lag", "H", "HL"]])).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return {"coef": float(res.params["HL"]), "t": float(res.tvalues["HL"]), "p": float(res.pvalues["HL"]), "n": int(len(df))}


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    order = np.argsort(ps)
    rej = [False] * len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - rank):
            rej[i] = True
        else:
            break
    return rej


def reversal_strategy(r: pd.Series, high: pd.Series, costs_bp=(0, 2, 5, 10)) -> dict:
    d = pd.DataFrame({"r": r, "lag": r.shift(1), "H": high}).dropna()
    pos = (-np.sign(d["lag"]) * d["H"]).astype(float)
    turn = pos.diff().abs().fillna(0)
    out = {"days_in_market_pct": round(100 * float((pos != 0).mean()), 1), "turnover_per_year": round(float(turn.mean() * 252), 1)}
    for c in costs_bp:
        net = pos * d["r"] - turn * c / 1e4
        out[f"cost_{c}bp"] = {"ann_ret_pct": round(100 * float(net.mean() * 252), 2), "sharpe": round(float(net.mean() / net.std() * np.sqrt(252)), 2)}
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    data = {n: fetch_one(n, t)["ret"].dropna() for n, t in MARKETS.items()}
    summary: dict = {"params": {"WINS": WINS, "QS": [round(q, 3) for q in QS], "HAC_LAGS": HAC_LAGS, "primary_spec": [VOL_WIN, round(Q, 3)]}}

    # 1) 規格曲線（全家族）
    grid = []
    for m, r in data.items():
        for w, q in product(WINS, QS):
            res = inter(r, flags(r, w, q))
            grid.append({"market": m, "win": w, "q": round(q, 3), **res})
    g = pd.DataFrame(grid)
    g["holm_sig"] = holm(g["p"].tolist())
    g.to_csv(OUT / "spec_curve.csv", index=False)
    summary["spec_curve"] = {
        m: {
            "n_specs": int(len(s)),
            "share_p_lt_005_pct": round(100 * float((s["p"] < 0.05).mean()), 1),
            "share_negative_coef_pct": round(100 * float((s["coef"] < 0).mean()), 1),
            "median_coef": round(float(s["coef"].median()), 3),
            "holm_sig_n": int(s["holm_sig"].sum()),
        }
        for m, s in g.groupby("market")
    }
    summary["spec_curve_family_size"] = int(len(g))

    # 主規格（60 日、0.67）的跨市場複製：家族 = 5 個市場
    prim = g[(g.win == VOL_WIN) & (g.q == round(Q, 3))].copy()
    prim["bonf5_sig"] = prim["p"] < 0.05 / len(prim)
    summary["primary_spec_by_market"] = prim[["market", "coef", "t", "p", "bonf5_sig"]].round(4).to_dict("records")

    # 2~4) 美國主規格的穩健性
    r = data["GSPC"]
    high = flags(r, VOL_WIN, Q)
    lo, hi = r.quantile(0.01), r.quantile(0.99)
    mask = pd.Series(True, index=r.index)
    for a, b in CRISES:
        mask.loc[a:b] = False
    rob = {
        "baseline_HAC": inter(r, high),
        "winsorized_1_99": inter(r, high, y=r.clip(lo, hi)),
        "excl_2008_2020_crises": inter(r, high, mask=mask),
    }
    for a, b in [("1990", "1999"), ("2000", "2009"), ("2010", "2019"), ("2020", "2026")]:
        rob[f"decade_{a}_{b}"] = inter(r.loc[a:b], high.loc[a:b])
    summary["gspc_robustness"] = {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in rob.items()}

    # 5) GARCH(1,1)-t 虛無：有波動聚集、無 AR
    am = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    fit = am.fit(disp="off")
    ps = []
    for _ in range(N_GARCH):
        sim = am.simulate(fit.params, nobs=len(r))["data"].to_numpy() / 100
        s = pd.Series(sim, index=r.index)
        ps.append(inter(s, flags(s, VOL_WIN, Q))["p"])
    summary["garch_null_reject_pct"] = round(100 * float((np.array(ps) < 0.05).mean()), 1)

    # 7) 經濟顯著性
    summary["reversal_strategy_gspc"] = reversal_strategy(r, high)
    summary["note_v1_power"] = {"ar1_se_250d": round(1 / np.sqrt(250), 3), "min_detectable_ar1_80power": round(2.8 / np.sqrt(250), 3)}

    (OUT / "robustness_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
