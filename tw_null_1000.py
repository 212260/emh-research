"""負對照 1000 次（委員會建議：至少 1,000 次置換以校準偽陽性率）。

A. 高波動交互項（日期分群 SE）的符號翻轉虛無：
   (1) 主結果樣本：Q3~Q5、排除前一日漲跌停（觀察值約 -0.034、t=-4.2）
   (2) 最不流動組 Q1 基準（觀察值約 +0.052、t=13.8）
   每次模擬：全體個股日報酬各自隨機正負號翻轉（保留 |r| 與狀態旗標 H），重算落後項與交互項。
   以封閉解 OLS＋依日期分群的穩健共變異數實作（CR0），先用真實資料核對與 statsmodels 一致。
B. 個股年 alpha 檢定的大小（size）：隨機 250 檔股票，CAPM 與 FF3 各 1000 次，
   虛無 = 保留 beta、alpha=0、殘差整段隨機打亂；HAC（Bartlett, lag 5, t 分配）以 numpy 實作並先與 statsmodels 核對。
   報告原始拒絕率分布與 BH 後誤報數。
說明：A 的虛無只保留波動叢集，不保留漲跌停結構；B 的樣本為隨機 250 檔（非全市場），分布寬度會比全市場大。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from efficiency import bh_reject
from fetch_tw import load_market, load_returns
from tw_pricelimit import flags
from tw_stocks import panel

OUT = Path(__file__).parent / "output"
N_SIM = 1000
SEED = 20261218
LAGS = 5


# ---------- A ----------
def cluster_fit(y, lag, H, starts):
    X = np.column_stack([np.ones(len(y)), lag, H, H * lag])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ (X.T @ y)
    e = y - X @ b
    G = np.add.reduceat(X * e[:, None], starts, axis=0)
    V = XtXi @ (G.T @ G) @ XtXi
    return float(b[3]), float(b[3] / np.sqrt(V[3, 3]))


def part_a(rng) -> dict:
    rets, _ = load_returns(True)
    liq = pd.read_csv(OUT / "tw_liquidity_labels.csv", dtype={"stock_id": str})
    fl = flags(rets.columns, rets.index)
    base = panel(rets).reset_index().rename(columns={"index": "date"})
    base["year"] = pd.to_datetime(base["date"]).dt.year
    base = base.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    base = base.merge(fl[["stock_id", "date", "limit", "limit_prev"]], on=["stock_id", "date"], how="left").sort_values(["stock_id", "date"]).reset_index(drop=True)
    base["limit"] = base["limit"].fillna(False).astype(bool)
    base["limit_lag"] = base["limit_prev"].fillna(False).astype(bool)  # 前一個「市場交易日」是否漲跌停
    r, lag, H = base["r"].to_numpy(), base["lag"].to_numpy(), base["H"].to_numpy(float)
    sc = pd.factorize(base["stock_id"])[0]
    dc = pd.factorize(base["date"], sort=True)[0]
    prev = np.r_[np.nan, r[:-1]]
    valid = np.r_[False, sc[1:] == sc[:-1]] & np.isclose(prev, lag, atol=1e-12, rtol=1e-6)
    sets = {
        "Q3to5_excl_prev_day_limit": valid & (~base["limit_lag"].to_numpy()) & (base["q"].to_numpy() >= 3),
        "Q1_baseline": valid & (base["q"].to_numpy() == 1),
    }
    out = {"n_sim": N_SIM}
    for name, m in sets.items():
        idx = np.flatnonzero(m)
        idx = idx[np.argsort(dc[idx], kind="stable")]
        d = dc[idx]
        starts = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
        c0, t0 = cluster_fit(r[idx], lag[idx], H[idx], starts)
        # 與 statsmodels 核對
        X = sm.add_constant(pd.DataFrame({"lag": lag[idx], "H": H[idx], "HL": H[idx] * lag[idx]}))
        ref = sm.OLS(r[idx], X).fit(cov_type="cluster", cov_kwds={"groups": d})
        assert abs(ref.params["HL"] - c0) < 1e-9 and abs(ref.tvalues["HL"] - t0) / abs(t0) < 0.01, (ref.tvalues["HL"], t0)
        cs, ts = np.empty(N_SIM), np.empty(N_SIM)
        for k in range(N_SIM):
            s = rng.integers(0, 2, len(r)) * 2.0 - 1.0
            rp = r * s
            cs[k], ts[k] = cluster_fit(rp[idx], rp[idx - 1], H[idx], starts)
        out[name] = {
            "n_obs": int(len(idx)),
            "observed_coef": round(c0, 4),
            "observed_t": round(t0, 2),
            "null_coef_mean": round(float(cs.mean()), 5),
            "null_coef_sd": round(float(cs.std()), 5),
            "null_t_sd": round(float(ts.std()), 3),
            "null_size_abs_t_gt_1.96_pct": round(100 * float((np.abs(ts) > 1.96).mean()), 2),
            "null_abs_t_95th_pct": round(float(np.quantile(np.abs(ts), 0.95)), 3),
            "empirical_p_two_sided": round(float((1 + (np.abs(ts) >= abs(t0)).sum()) / (1 + N_SIM)), 4),
        }
        print(name, out[name], flush=True)
    return out


# ---------- B ----------
def hac_p(y, Xc):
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
    return float(2 * stats.t.sf(abs(t), n - k))


def build_blocks(r, X, years):
    """回傳各曆年（>=150 筆）的切片。"""
    out = []
    for yr in np.unique(years):
        ii = np.flatnonzero(years == yr)
        if len(ii) >= 150:
            out.append(ii)
    return out


def part_b(rng) -> dict:
    rets, _ = load_returns(True)
    mkt = load_market().rename("mkt")
    fac = pd.read_parquet(OUT.parent / "data/tw/ff3_tw.parquet")
    models = {"CAPM": mkt.to_frame(), "FF3": pd.concat([mkt, fac], axis=1, join="inner").dropna()}
    pick = rng.choice(np.array(rets.columns), size=250, replace=False)
    res = {"stocks_sampled": 250, "n_sim": N_SIM}
    for mname, X in models.items():
        stocks = []
        for sid in pick:
            d = pd.concat([rets[sid].rename("r"), X], axis=1, join="inner").dropna()
            if len(d) < 150:
                continue
            Xv, y = d[X.columns].to_numpy(), d["r"].to_numpy()
            fit = sm.OLS(y, sm.add_constant(Xv)).fit()
            blocks = build_blocks(y, Xv, d.index.year.to_numpy())
            if not blocks:
                continue
            stocks.append((Xv, fit.params[1:], fit.resid, blocks, y))
        # 核對 numpy HAC 與 statsmodels
        Xv, bb, ee, blocks, y = stocks[0]
        ii = blocks[0]
        ref = sm.OLS(y[ii], sm.add_constant(Xv[ii])).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS}, use_t=True).pvalues[0]
        mine = hac_p(y[ii], np.column_stack([np.ones(len(ii)), Xv[ii]]))
        assert abs(ref - mine) < 1e-6, (ref, mine)
        # 觀察值（同一樣本）
        obs = [hac_p(y[ii], np.column_stack([np.ones(len(ii)), Xv[ii]])) for (Xv, bb, ee, blocks, y) in stocks for ii in blocks]
        obs = np.array(obs)
        raw_rates, bh_n = np.empty(N_SIM), np.empty(N_SIM)
        for k in range(N_SIM):
            ps = []
            for Xv, bb, ee, blocks, _ in stocks:
                ys = Xv @ bb + rng.permutation(ee)
                for ii in blocks:
                    ps.append(hac_p(ys[ii], np.column_stack([np.ones(len(ii)), Xv[ii]])))
            ps = np.array(ps)
            raw_rates[k] = (ps < 0.05).mean()
            bh_n[k] = bh_reject(ps, 0.05).sum()
        res[mname] = {
            "n_tests_per_sim": int(len(obs)),
            "observed_raw_reject_pct_same_sample": round(100 * float((obs < 0.05).mean()), 2),
            "null_raw_reject_pct_mean": round(100 * float(raw_rates.mean()), 2),
            "null_raw_reject_pct_2.5_97.5": [round(100 * float(np.quantile(raw_rates, q)), 2) for q in (0.025, 0.975)],
            "null_bh_false_rejections_mean": round(float(bh_n.mean()), 3),
            "share_of_sims_with_any_bh_rejection_pct": round(100 * float((bh_n > 0).mean()), 1),
        }
        print(mname, res[mname], flush=True)
    return res


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = {"A_interaction_signflip": part_a(rng), "B_alpha_size": part_b(rng)}
    (OUT / "tw_summary_null1000.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
