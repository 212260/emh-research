"""下載建 FF3 因子所需的個股資料（FinMind 免費 API）：
  TaiwanStockPER          每日 PER / PBR / 殖利率（PBR 的倒數 = 淨值市價比 B/M）
  TaiwanStockShareholding 每日 NumberOfSharesIssued（已發行股數；市值 = 未還原收盤價 × 股數）
每檔 2 個請求，遇額度限制自動等 10 分鐘續跑；已快取的不重抓。

用法：python fetch_fund.py
"""
import time

import pandas as pd

from fetch_tw import DIR, RateLimit, api, build_universe, cached


def raw_fund(sid: str) -> None:
    cached(f"per_{sid}", lambda: api("TaiwanStockPER", data_id=sid, start_date="2004-01-01"))
    cached(f"sh_{sid}", lambda: api("TaiwanStockShareholding", data_id=sid, start_date="2004-01-01"))
    time.sleep(0.5)


if __name__ == "__main__":
    uni = build_universe(full=True)
    # 只抓有價格資料的股票（價格檔存在且非空）
    ids = []
    for sid in uni["stock_id"]:
        p = DIR / f"px_{sid}.parquet"
        if p.exists() and len(pd.read_parquet(p)) >= 750:
            ids.append(sid)
    todo = [s for s in ids if not ((DIR / f"per_{s}.parquet").exists() and (DIR / f"sh_{s}.parquet").exists())]
    print(f"to fetch: {len(todo)} stocks (of {len(ids)})", flush=True)
    t0, done, failed = time.time(), 0, []
    for sid in todo:
        while True:
            try:
                raw_fund(sid)
                done += 1
                break
            except RateLimit as e:
                print(f"[{time.strftime('%H:%M:%S')}] 額度限制，已完成 {done}，等 10 分鐘再續：{e}", flush=True)
                time.sleep(600)
            except Exception as e:  # noqa: BLE001
                print(f"skip {sid}: {e}", flush=True)
                failed.append(sid)
                break
        if done % 50 == 0 and done:
            print(f"[{time.strftime('%H:%M:%S')}] fetched {done}/{len(todo)}，已用 {(time.time() - t0) / 60:.1f} 分鐘", flush=True)
    print(f"DONE fetched {done}, failed {len(failed)}", flush=True)
