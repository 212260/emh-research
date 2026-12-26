"""以日內最高／最低價估計買賣價差（Corwin-Schultz 2012），供成本模型用。

只用已知資訊：個股第 t 日的價差估計 = 截至 t-1 日、近 20 個交易日 CS 價差的平均（至少 10 筆，下限 0）。
CS 估計值是比例價差（來回成交一次約付一個完整價差）。高低價受跳動單位與漲跌停影響，雜訊大，只當敏感度，不當實測。
輸出：data/tw/cs_spread.parquet（stock_id, date, cs20）。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_tw import build_universe

DIR = Path(__file__).parent / "data/tw"
K = 3 - 2 * np.sqrt(2)


def cs_series(px: pd.DataFrame) -> pd.Series:
    px = px.assign(date=pd.to_datetime(px["date"]))
    px = px[(px["Trading_Volume"] > 0) & (px["max"] > 0) & (px["min"] > 0) & (px["max"] >= px["min"])].sort_values("date").drop_duplicates("date")
    h, l = px["max"].to_numpy(float), px["min"].to_numpy(float)
    b1 = np.log(h / l) ** 2
    beta = b1[1:] + b1[:-1]
    gamma = np.log(np.maximum(h[1:], h[:-1]) / np.minimum(l[1:], l[:-1])) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / K - np.sqrt(gamma / K)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    s = np.clip(s, 0, 0.2)  # 負值依原文設 0；上限 20% 防極端值
    return pd.Series(s, index=px["date"].iloc[1:].to_numpy())


def main() -> None:
    uni = build_universe(True)
    parts = []
    for sid in uni["stock_id"]:
        f = DIR / f"px_{sid}.parquet"
        if not f.exists():
            continue
        px = pd.read_parquet(f)
        if px.empty or "max" not in px.columns:
            continue
        s = cs_series(px[["date", "Trading_Volume", "max", "min"]])
        if len(s) < 50:
            continue
        c = s.rolling(20, min_periods=10).mean().shift(1)
        parts.append(pd.DataFrame({"stock_id": sid, "date": c.index, "cs20": c.to_numpy()}).dropna())
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(DIR / "cs_spread.parquet")
    print(len(out), out["cs20"].describe().round(5).to_dict())


if __name__ == "__main__":
    main()
