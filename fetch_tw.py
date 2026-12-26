"""台股個股資料：FinMind 免費 API（無 token），含已下市股票以降低存活者偏誤。

股票池（事前凍結規則）：
  現役：上市／上櫃、4 位數代號、首碼 1-9（排除 ETF 00xx）、排除 91xx（TDR）
  已下市：同樣的代號規則，下市日 >= 2005-01-01（FinMind 價格資料多半從 2003/2004 起）
  兩者合併後以 seed=42 均勻隨機抽 N_STOCKS 檔。
還原：用「除權息結果」的 before_price／after_price 比值往前還原（等同含股利再投資）。
市場：發行量加權股價「報酬」指數（含股利），避免用價格指數造成 alpha 偏高。
快取：data/tw/*.parquet，已存在不重抓；遇到額度限制就停，下次續跑。
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

U = "https://api.finmindtrade.com/api/v4/data"
START = "2004-02-11"
N_STOCKS = 100
SEED = 42
BAD_RET = 0.25  # 單日還原報酬超過此值視為可疑（漲跌幅上限 7%/10%），設為 NaN 並計數
DIR = Path(__file__).parent / "data" / "tw"


class RateLimit(Exception):
    pass


def api(dataset: str, **kw) -> pd.DataFrame:
    for attempt in range(3):
        r = requests.get(U, params={"dataset": dataset, **kw}, timeout=120)
        j = r.json()
        if j.get("status") == 200:
            return pd.DataFrame(j.get("data", []))
        msg = str(j.get("msg", ""))
        if "limit" in msg.lower() or j.get("status") in (402, 429):
            raise RateLimit(msg)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{dataset} {kw} failed: {j}")


def cached(name: str, fn) -> pd.DataFrame:
    p = DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = fn()
    DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    return df


def build_universe(full: bool = False) -> pd.DataFrame:
    p = DIR / ("universe_full.csv" if full else "universe.csv")
    if p.exists():
        return pd.read_csv(p, dtype={"stock_id": str})
    info = cached("info", lambda: api("TaiwanStockInfo"))
    de = cached("delisting", lambda: api("TaiwanStockDelisting"))

    def ok(s: pd.Series) -> pd.Series:
        return s.str.fullmatch(r"[1-9]\d{3}") & ~s.str.startswith("91")

    act = info[info["type"].isin(["twse", "tpex"]) & ok(info["stock_id"])].drop_duplicates("stock_id")
    act = act.assign(delisted=False)[["stock_id", "stock_name", "delisted"]]
    de = de.assign(date=pd.to_datetime(de["date"]))
    dl = de[ok(de["stock_id"]) & (de["date"] >= "2005-01-01")].drop_duplicates("stock_id")
    dl = dl.assign(delisted=True)[["stock_id", "stock_name", "delisted"]]
    pool = pd.concat([act[~act.stock_id.isin(dl.stock_id)], dl]).reset_index(drop=True)
    if full:
        sample = pool.sort_values("stock_id").reset_index(drop=True)
    else:
        sample = pool.sample(N_STOCKS, random_state=SEED).sort_values("stock_id").reset_index(drop=True)
    DIR.mkdir(parents=True, exist_ok=True)
    sample.to_csv(p, index=False)
    print(f"pool={len(pool)} (delisted {int(pool.delisted.sum())}), used {len(sample)}, delisted in it {int(sample.delisted.sum())}", flush=True)
    return sample


def raw_stock(sid: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    px = cached(f"px_{sid}", lambda: api("TaiwanStockPrice", data_id=sid, start_date=START, end_date="2026-12-31"))
    dv = cached(f"dv_{sid}", lambda: api("TaiwanStockDividendResult", data_id=sid, start_date=START))
    time.sleep(0.5)
    return px, dv


def adj_returns(px: pd.DataFrame, dv: pd.DataFrame) -> tuple[pd.Series, int]:
    """回傳還原後的對數日報酬與被剔除的可疑報酬筆數。"""
    if px.empty:
        return pd.Series(dtype=float), 0
    px = px.assign(date=pd.to_datetime(px["date"]))
    px = px[px["Trading_Volume"] > 0].sort_values("date").drop_duplicates("date")
    close = px.set_index("date")["close"].astype(float)
    close = close[close > 0]
    factor = pd.Series(1.0, index=close.index)
    if not dv.empty:
        d = dv.assign(date=pd.to_datetime(dv["date"])).dropna(subset=["before_price", "after_price"])
        d = d[(d["before_price"] > 0) & (d["after_price"] > 0)]
        for _, row in d.iterrows():
            f = row["after_price"] / row["before_price"]
            # 還原因子範圍 (0.05, 1]。2026-12-20 診斷（tw_* 全部 26,398 筆除權息）：被略過的只有 31 筆——
            # f<=0.2 僅 1 筆（8913，2018-06-04，f=0.087，未還原時單日 -235%，被當可疑報酬剔除；放寬到 0.05 後還原為 +9.4%）；
            # f>1（減資等）30 筆，還原後單日報酬並未變小（中位數 |報酬| 0.027 vs 未還原 0.025，最大 f=1.18 反而由 +3.7% 變 -13.1%），
            # 資料欄位疑似不可靠，故維持略過。
            if 0.05 < f <= 1.0:
                factor[factor.index < row["date"]] *= f
    adj = close * factor
    ret = np.log(adj).diff().dropna()
    bad = ret.abs() > BAD_RET
    ret = ret.mask(bad)
    return ret, int(bad.sum())


MIN_OBS = 750  # 研究用的報酬筆數門檻；預先登記 R2 的 S3 檢定會改成 1


def load_market() -> pd.Series:
    df = cached("taiex_tr", lambda: api("TaiwanStockTotalReturnIndex", data_id="TAIEX", start_date="2003-01-01"))
    s = df.assign(date=pd.to_datetime(df["date"])).set_index("date")["price"].astype(float).sort_index()
    return np.log(s).diff().dropna().rename("mkt")


def load_returns(full: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳（個股報酬寬表, 股票池表）。只用已快取的股票。"""
    uni = build_universe(full)
    cols, flagged = {}, {}
    for sid in uni["stock_id"]:
        if not (DIR / f"px_{sid}.parquet").exists():
            continue
        px, dv = pd.read_parquet(DIR / f"px_{sid}.parquet"), pd.read_parquet(DIR / f"dv_{sid}.parquet")
        r, nbad = adj_returns(px, dv)
        if len(r) >= MIN_OBS:
            cols[sid] = r
            flagged[sid] = nbad
    uni = uni[uni["stock_id"].isin(cols)].assign(n_bad_ret=lambda d: d["stock_id"].map(flagged))
    return pd.DataFrame(cols), uni


if __name__ == "__main__":
    import sys

    full = "full" in sys.argv
    uni = build_universe(full)
    load_market()
    todo = [s for s in uni["stock_id"] if not ((DIR / f"px_{s}.parquet").exists() and (DIR / f"dv_{s}.parquet").exists())]
    print(f"to fetch: {len(todo)} stocks", flush=True)
    t0, done, failed = time.time(), 0, []
    for sid in todo:
        while True:
            try:
                raw_stock(sid)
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
    r, u = load_returns(full)
    print(f"DONE usable stocks: {r.shape[1]}, delisted among them: {int(u.delisted.sum())}, suspicious returns dropped: {int(u.n_bad_ret.sum())}, failed: {len(failed)}", flush=True)
