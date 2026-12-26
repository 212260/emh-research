"""台股全市場流動性分層：看 alpha 與高波動狀態自相關是不是被低流動性股票主導。

流動性 = 前一曆年「成交金額」(Trading_money) 的中位數（不含當年資料，避免用到未來）。
每年在橫斷面分 5 組（Q1 最不流動 … Q5 最流動）；股票×年一個標籤，第一個資料年沒有前一年所以不入樣。
A：沿用 tw_alpha_stock_year_ff3_arith.csv（FF3）與 tw_alpha_stock_year_full_arith.csv（CAPM，皆算術報酬、rf=1%）的逐股逐年 alpha。
B：沿用 tw_stocks.panel（個股自身高波動標記），依該日所屬股票年的流動性分組，各組跑合併交互項（日期分群 SE）。
這是描述性分層，不是新的假說檢定；組別分界為事後固定的五等分。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from efficiency import bh_reject
from fetch_tw import load_returns
from tw_stocks import ALPHA, panel, pooled

DIR = Path(__file__).parent / "data/tw"
OUT = Path(__file__).parent / "output"


def liquidity_table(sids: list[str]) -> pd.DataFrame:
    rows = []
    for sid in sids:
        px = pd.read_parquet(DIR / f"px_{sid}.parquet", columns=["date", "Trading_money", "Trading_Volume"])
        px = px[px["Trading_Volume"] > 0]
        yr = pd.to_datetime(px["date"]).dt.year
        med = px.groupby(yr)["Trading_money"].median()
        for y, v in med.items():
            rows.append({"stock_id": sid, "year": int(y) + 1, "liq": float(v)})  # 用於下一年
    t = pd.DataFrame(rows)
    t = t[t["liq"] > 0]
    t["q"] = t.groupby("year")["liq"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    return t.dropna(subset=["q"]).astype({"q": int})


def main() -> None:
    rets, uni = load_returns(True)
    liq = liquidity_table(list(rets.columns))
    liq.to_csv(OUT / "tw_liquidity_labels.csv", index=False)
    out = {"liq_median_money_by_q_twd": liq.groupby("q")["liq"].median().round(0).to_dict()}

    # A：alpha 依流動性分層
    A = {}
    for name, f in [("ff3", "tw_alpha_stock_year_ff3_arith.csv"), ("capm", "tw_alpha_stock_year_full_arith.csv")]:
        d = pd.read_csv(OUT / f, dtype={"stock_id": str}).merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
        d["raw"] = d["p"] < ALPHA
        d["bh"] = bh_reject(d["p"].to_numpy(), ALPHA)
        g = d.groupby("q")
        A[name] = {
            "n_tests": int(len(d)),
            "by_q": {
                int(q): {
                    "n": int(len(x)),
                    "mean_alpha_ann_pct": round(100 * float(x["alpha_ann"].mean()), 2),
                    "median_alpha_ann_pct": round(100 * float(x["alpha_ann"].median()), 2),
                    "share_negative_pct": round(100 * float((x["alpha_ann"] < 0).mean()), 1),
                    "raw_reject_pct": round(100 * float(x["raw"].mean()), 2),
                    "bh_reject_n": int(x["bh"].sum()),
                    "delisted_share_pct": round(100 * float(x["delisted"].mean()), 1),
                }
                for q, x in g
            },
        }
    out["A_alpha_by_liquidity"] = A

    # B：高波動狀態 AR(1) 交互項依流動性分層
    base = panel(rets).reset_index().rename(columns={"index": "date"})
    base["year"] = pd.to_datetime(base["date"]).dt.year
    base = base.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"]).set_index("date")
    B = {}
    for q in range(1, 6):
        B[q] = pooled(base[base["q"] == q])
    out["B_highvol_interaction_by_q"] = B
    b2 = base[base.index >= "2015-01-01"]
    out["B_from_2015_by_q"] = {q: pooled(b2[b2["q"] == q]) for q in range(1, 6)}

    (OUT / "tw_summary_liquidity.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
