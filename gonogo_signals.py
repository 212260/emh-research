"""把研究中找到的三個候選型態轉成 gonogo.py 的訊號 CSV（寫到 output/gonogo/signals/）。

reversal_liquid     Q3~Q5、前日非漲跌停、高波動日，依前日報酬反向
reversal_top10      同上，只取前日絕對報酬最大的 10%（切點是看過結果後定的）
continuation_q1     最不流動組（Q1）高波動日，順著前日報酬方向
"""
import numpy as np
import pandas as pd

from fetch_tw import load_market, load_returns
from gonogo import OUT, ROOT
from tw_pricelimit import flags
from tw_reversal_robust import build
from tw_stocks import panel


def main() -> None:
    rets, _ = load_returns(True)
    cal = load_market().index
    liq = pd.read_csv(ROOT / "output" / "tw_liquidity_labels.csv", dtype={"stock_id": str})

    def signal(d: pd.DataFrame, sign: float) -> pd.DataFrame:
        day = cal[cal.get_indexer(d["date"]) - 1]  # 訊號日 = 報酬日的前一個市場交易日
        return pd.DataFrame({"date": day, "stock_id": d["stock_id"].to_numpy(), "position": sign * np.sign(d["lag"].to_numpy())})

    rev = build(rets, liq, flags(rets.columns, rets.index))
    rev = rev[(rev["H"] == 1) & (rev["lag"] != 0)].reset_index()

    base = panel(rets).reset_index().rename(columns={"index": "date"})
    base["year"] = pd.to_datetime(base["date"]).dt.year
    base = base.merge(liq[["stock_id", "year", "q"]], on=["stock_id", "year"])
    q1 = base[(base["q"] == 1) & (base["H"] == 1) & (base["lag"] != 0)]

    out = OUT / "signals"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in {
        "reversal_liquid": signal(rev, -1.0),
        "reversal_top10": signal(rev[rev["lag"].abs() > rev["lag"].abs().quantile(0.9)], -1.0),
        "continuation_q1": signal(q1, 1.0),
    }.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(name, len(df))


if __name__ == "__main__":
    main()
