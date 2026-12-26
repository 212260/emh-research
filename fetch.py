"""下載並快取指數日資料（已存在就不重抓）。

用法：python fetch.py
輸出：data/cache/<代號>.parquet，欄位 close、ret（對數報酬）
註：yfinance 的 ^TWII 是價格指數，不含股利，結果判讀時要留意。
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = {"GSPC": "^GSPC", "TWII": "^TWII"}
START = "1990-01-01"
CACHE = Path(__file__).parent / "data" / "cache"


def fetch_one(name: str, ticker: str, retries: int = 3) -> pd.DataFrame:
    path = CACHE / f"{name}.parquet"
    if path.exists():
        print(f"[cache] {name}")
        return pd.read_parquet(path)
    for i in range(retries):
        try:
            df = yf.download(ticker, start=START, auto_adjust=True, progress=False)
            if df.empty:
                raise RuntimeError("empty result")
            close = df["Close"].squeeze().dropna()
            out = pd.DataFrame({"close": close})
            out["ret"] = np.log(out["close"]).diff()
            out = out.dropna()
            CACHE.mkdir(parents=True, exist_ok=True)
            out.to_parquet(path)
            print(f"[fetch] {name}: {len(out)} rows, {out.index[0].date()} ~ {out.index[-1].date()}")
            return out
        except Exception as e:  # noqa: BLE001
            print(f"[retry {i + 1}/{retries}] {name}: {e}")
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed to fetch {name}")


def load_all() -> dict[str, pd.DataFrame]:
    return {n: fetch_one(n, t) for n, t in TICKERS.items()}


if __name__ == "__main__":
    load_all()
