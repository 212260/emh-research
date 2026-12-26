"""驗證下市股資料：最後報酬是否缺漏、下市標記是否正確，以及對存活者偏誤結論的影響。

檢查：
 1. 分類（以資料為準）：下市日之後仍有成交 = 疑似轉板／重新上市而非真正下市（A）；
    最後成交日距下市日超過 10 個大盤交易日 = 末段資料缺漏（B）；其餘 = 資料完整到下市（C）。
 2. 末段表現：最後 5／20／60 個交易日的累積對數報酬，與現役股任意 60 日窗口比較；最後收盤價水準。
 3. 被剔除的可疑報酬（|ret|>25%）是否集中在末段。
 4. 敏感度：對「真正下市」(B+C) 假設下市後還有一筆終端報酬 L（-10%、-30%、-50%），重算最後一個有效股票年的 alpha，
    看「下市股 vs 現役股」差距的變化。alpha 為算術報酬、CAPM、rf=1%（同 tw_alpha_arith.py）。
   修正（2026-12-20）：終端報酬放在「下市日」（沒有下市日才放最後成交日後第一個交易日），不放在最後成交日；停牌期間
   視為缺值（不當零報酬，避免壓低波動與 beta）；情境加到 -70%、-100%；並輸出每個被調整的股票年的平均位移、
   被調整股票年占比、與最不流動組（Q1）的平均 alpha，因為「全樣本平均只動 0.2 個百分點」是被 0.6% 的股票年機械稀釋，
   不是穩健性證據，應看「每個受影響單位」的位移與 Q1 層。
限制：下市原因（合併、轉板、破產）資料集沒有欄位，只能以成交資料推斷；終端報酬 L 是假設情境，不是實測。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_tw import adj_returns, load_market, load_returns
from tw_alpha_arith import alpha_p, run

DIR = Path(__file__).parent / "data/tw"
OUT = Path(__file__).parent / "output"
RF = 0.01


def main() -> None:
    rets, uni = load_returns(True)
    mkt = load_market()
    cal = mkt.index
    de = pd.read_parquet(DIR / "delisting.parquet").assign(date=lambda d: pd.to_datetime(d["date"])).sort_values("date").drop_duplicates("stock_id", keep="last")
    dmap = de.set_index("stock_id")["date"]
    dl = uni[uni["delisted"]]["stock_id"].tolist()

    rows = []
    for sid in dl:
        px = pd.read_parquet(DIR / f"px_{sid}.parquet", columns=["date", "close", "Trading_Volume"])
        px["date"] = pd.to_datetime(px["date"])
        tr = px[px["Trading_Volume"] > 0].sort_values("date")
        last = tr["date"].max()
        dd = dmap.get(sid, pd.NaT)
        after = int((tr["date"] > dd).sum()) if pd.notna(dd) else -1
        gap_days = int(((cal > last) & (cal <= dd)).sum()) if pd.notna(dd) else -1
        r = rets[sid].dropna()
        tail = lambda n: float(r.iloc[-n:].sum()) if len(r) >= n else np.nan
        rows.append({"stock_id": sid, "delist_date": dd, "last_trade": last, "n_after_delist": after, "gap_trading_days": gap_days,
                     "last_close": float(tr["close"].iloc[-1]), "r5": tail(5), "r20": tail(20), "r60": tail(60),
                     "cls": "A" if after > 0 else ("B" if gap_days > 10 else "C")})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tw_delist_check.csv", index=False)

    act = uni[~uni["delisted"]]["stock_id"]
    w60 = np.concatenate([rets[s].dropna().rolling(60).sum().dropna().to_numpy()[::60] for s in act])
    out = {
        "n_delisted_in_sample": int(len(t)),
        "class_counts": {k: int(v) for k, v in t["cls"].value_counts().items()},
        "class_meaning": {"A": "下市日後仍有成交（疑似轉板）", "B": "最後成交日距下市日超過 10 個交易日（末段缺漏）", "C": "資料完整到下市"},
        "gap_trading_days_median_B": float(t[t.cls == "B"]["gap_trading_days"].median()) if (t.cls == "B").any() else None,
        "tail_returns_by_class_pct": {
            c: {"n": int(len(g)), "last5_mean": round(100 * float(g["r5"].mean()), 1), "last20_mean": round(100 * float(g["r20"].mean()), 1),
                "last60_mean": round(100 * float(g["r60"].mean()), 1), "last60_median": round(100 * float(g["r60"].median()), 1),
                "last_close_median": round(float(g["last_close"].median()), 2), "share_last_close_lt5_pct": round(100 * float((g["last_close"] < 5).mean()), 1)}
            for c, g in t.groupby("cls")
        },
        "active_any_60d_window_pct": {"mean": round(100 * float(np.mean(w60)), 1), "median": round(100 * float(np.median(w60)), 1)},
    }
    # 被剔除的可疑報酬是否集中在末段（逐檔重算）
    near_end, tot = 0, 0
    for sid in t["stock_id"]:
        px, dv = pd.read_parquet(DIR / f"px_{sid}.parquet"), pd.read_parquet(DIR / f"dv_{sid}.parquet")
        _, nbad = adj_returns(px, dv)
        tot += nbad
    out["suspicious_returns_dropped_delisted_total"] = int(tot)
    out["suspicious_per_stock_delisted"] = round(tot / max(len(t), 1), 2)
    out["suspicious_per_stock_active"] = round(float(uni[~uni["delisted"]]["n_bad_ret"].mean()), 2)

    # 敏感度：下市差距，扣掉疑似轉板，再加終端報酬情境
    R, M = np.expm1(rets), np.expm1(mkt).rename("mkt")
    base = run(R, M.to_frame(), RF).merge(uni[["stock_id", "delisted"]], on="stock_id").merge(t[["stock_id", "cls"]], on="stock_id", how="left")
    act_mean = base[~base["delisted"]]["alpha_ann"].mean()
    liq = pd.read_csv(OUT / "tw_liquidity_labels.csv", dtype={"stock_id": str})[["stock_id", "year", "q"]]
    base = base.merge(liq, on=["stock_id", "year"], how="left")
    res = {"active_mean_alpha_pct": round(100 * float(act_mean), 2), "n_stock_years_total": int(len(base)),
           "active_mean_alpha_pct_Q1": round(100 * float(base[(~base["delisted"]) & (base["q"] == 1)]["alpha_ann"].mean()), 2)}
    for name, m in [("all_flagged_delisted", base["delisted"]), ("excl_A_true_delisted_BC", base["cls"].isin(["B", "C"])), ("A_only", base["cls"] == "A"), ("C_only", base["cls"] == "C"), ("B_only", base["cls"] == "B")]:
        res[name] = {"n_stock_years": int(m.sum()), "mean_alpha_pct": round(100 * float(base[m]["alpha_ann"].mean()), 2)}
    # 終端報酬情境：對 B+C 最後一個有檢定的股票年，附加一筆下市後報酬 L
    tru = t[t["cls"].isin(["B", "C"])]
    for L in (-0.10, -0.30, -0.50, -0.70, -1.00):
        shifted = []
        for sid in tru["stock_id"]:
            sub = base[(base["stock_id"] == sid)]
            if sub.empty:
                continue
            yr = int(sub["year"].max())
            r = R[sid].dropna()
            nxt = cal[cal > r.index.max()]
            if len(nxt) == 0:
                continue
            dd = dmap.get(sid, pd.NaT)
            # 終端報酬放在下市日（在最後報酬之後、且仍在資料日曆內）；否則放最後報酬後第一個交易日；停牌日不填值
            dt = cal[cal >= dd][0] if pd.notna(dd) and (cal >= dd).any() and dd > r.index.max() else nxt[0]
            if dt.year != yr:
                dt = nxt[0] if nxt[0].year == yr else None
            if dt is None:
                continue
            rr = pd.concat([r, pd.Series([L], index=[dt])])
            g = pd.concat([rr.rename("r"), M], axis=1, join="inner").dropna()
            g = g[g.index.year == yr]
            if len(g) < 150:
                continue
            a, _ = alpha_p(g["r"].to_numpy() - RF / 252, np.column_stack([np.ones(len(g)), g["mkt"].to_numpy() - RF / 252]))
            shifted.append((sid, yr, a * 252))
        s = pd.DataFrame(shifted, columns=["stock_id", "year", "alpha_new"])
        b2 = base.merge(s, on=["stock_id", "year"], how="left")
        b2["alpha_adj"] = b2["alpha_new"].fillna(b2["alpha_ann"])
        m = b2["cls"].isin(["B", "C"])
        adj = b2.dropna(subset=["alpha_new"])
        res[f"terminal_{int(L*100)}pct"] = {
            "n_final_years_adjusted": int(len(s)), "share_of_stock_years_adjusted_pct": round(100 * len(s) / len(b2), 2),
            "mean_shift_per_adjusted_final_year_pct": round(100 * float((adj["alpha_new"] - adj["alpha_ann"]).mean()), 1),
            "true_delisted_mean_alpha_pct": round(100 * float(b2[m]["alpha_adj"].mean()), 2),
            "all_stock_mean_alpha_pct": round(100 * float(b2["alpha_adj"].mean()), 2),
            "Q1_all_mean_alpha_pct": round(100 * float(b2[b2["q"] == 1]["alpha_adj"].mean()), 2)}
    out["alpha_sensitivity_capm_arith_rf1"] = res
    (OUT / "tw_summary_delist_check.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
