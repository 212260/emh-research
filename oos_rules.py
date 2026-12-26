"""樣本外檢定（prereg/PREREGISTRATION.md v1）的資料規則 R1–R10 與 H1 估計。不下載任何資料。

需要的外部輸入（尚未取得）：
  listing：欄位 stock_id, list_date（上市／上櫃掛牌日，R3）
  actions：欄位 stock_id, date, prev_close, ref_price（減資／分割／面額變更的恢復買賣參考價，R5）
兩者缺一時只能以 draft=True 試跑，結果不是登記的規格。

登記文件沒寫死、本檔採用的解讀（改動前先看）：
  * R5「停牌後跳價」= 中間缺至少一個市場交易日、|單日對數報酬| > log(1.105)、且查不到參考價。
  * R7 除權息日用 dv 資料的官方漲跌停價（max_price／min_price）；2015-06-01 前上限 7%
    （只影響暖機資料，樣本外期間一律 10%）。
  * 市場交易日曆 = 股票池任一檔有成交的日期。
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from tw_pricelimit import CUT, limit_prices
from tw_stocks import own_vol_flag

OOS_START, OOS_END = pd.Timestamp("2027-01-01"), pd.Timestamp("2029-12-31")
JUMP = np.log(1.105)
MAX_RET = 0.25
SEED, N_SIM = 20261225, 1000


def in_universe(sid: str) -> bool:
    """R1：4 位數、首碼 1-9、排除 91xx（上市櫃別由呼叫端的股票池清單決定）。"""
    return bool(re.fullmatch(r"[1-9]\d{3}", sid)) and not sid.startswith("91")


def stock_frame(px: pd.DataFrame, dv: pd.DataFrame, calendar: pd.DatetimeIndex,
                list_date=None, actions: pd.DataFrame | None = None) -> pd.DataFrame:
    """單一股票：回傳以成交日為索引的 r（還原對數報酬，可為 NaN）、limit、money。"""
    px = px.assign(date=pd.to_datetime(px["date"]))
    px = px[(px["Trading_Volume"] > 0) & (px["close"] > 0)].sort_values("date").drop_duplicates("date")  # R10
    if list_date is not None:
        px = px[px["date"] >= pd.Timestamp(list_date)]  # R3
    px = px.set_index("date")
    if px.empty:
        return pd.DataFrame(columns=["r", "limit", "money"])
    close = px["close"].astype(float)
    r = np.log(close).diff()
    ref = close - px["spread"].astype(float)
    pct = np.where(px.index >= CUT, 0.10, 0.07)
    up, dn = limit_prices(ref.to_numpy(), pct)
    up, dn = pd.Series(up, index=px.index), pd.Series(dn, index=px.index)
    pos = pd.Series(calendar.get_indexer(px.index), index=px.index)
    prev_day = close.index.to_series().shift(1)

    handled = pd.Series(False, index=px.index)  # 這一筆報酬已用參考價處理

    def events(table: pd.DataFrame):
        """事件日若停牌，套用到事件日起的第一個成交日。"""
        for row in table.sort_values("date").itertuples():
            i = px.index.searchsorted(pd.Timestamp(row.date))
            if 0 < i < len(px.index):
                yield px.index[i], row

    if dv is not None and not dv.empty:
        for day, row in events(dv):
            before, after = row.before_price, row.after_price
            if before > 0 and after > 0 and 0.05 < after / before <= 1.0:  # R4
                r[day] -= np.log(after / before)
                handled[day] = True
            if getattr(row, "max_price", 0) > 0 and getattr(row, "min_price", 0) > 0:  # R7
                up[day], dn[day] = row.max_price, row.min_price
    if actions is not None and not actions.empty:
        for day, row in events(actions):
            if row.prev_close > 0 and row.ref_price > 0:  # R5
                r[day] = np.log(close[day] / row.ref_price)
                handled[day] = True
                u, d = limit_prices(np.array([row.ref_price]), np.array([0.10 if day >= CUT else 0.07]))
                up[day], dn[day] = u[0], d[0]

    gap = (pos - pos.shift(1) > 1) & prev_day.notna()
    r = r.mask(gap & ~handled & (r.abs() > JUMP))  # R5：查不到參考價
    r = r.mask(r.abs() > MAX_RET)                  # R6
    limit = ((close - up).abs() < 1e-6) | ((close - dn).abs() < 1e-6)
    return pd.DataFrame({"r": r, "limit": limit, "money": px["Trading_money"].astype(float)})


def liquidity_quintiles(frames: dict) -> pd.DataFrame:
    """R8：前一曆年成交金額中位數 > 0 的全部股票，逐年五等分。"""
    rows = []
    for sid in sorted(frames):
        f = frames[sid]
        for year, med in f["money"].groupby(f.index.year).median().items():
            if med > 0:
                rows.append((sid, int(year) + 1, float(med)))
    t = pd.DataFrame(rows, columns=["stock_id", "year", "liq"])
    t["q"] = t.groupby("year")["liq"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    return t


def build_sample(frames: dict, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """合格樣本（R2、R8、R9 與第 1 節）：date, stock_id, r, lag, H。"""
    liq = liquidity_quintiles(frames).set_index(["stock_id", "year"])["q"]
    parts = []
    for sid, f in frames.items():
        r = f["r"].dropna()
        if r.empty:
            continue
        full = f["r"].reindex(calendar)
        d = pd.DataFrame({
            "r": r,
            "lag": full.shift(1).reindex(r.index),
            "H": own_vol_flag(r),
            "limit_prev": f["limit"].reindex(calendar).shift(1).reindex(r.index),
        })
        d["stock_id"] = sid
        d = d.dropna(subset=["r", "lag", "H"])
        d = d[~d["limit_prev"].fillna(False).astype(bool)]
        parts.append(d)
    df = pd.concat(parts).rename_axis("date").reset_index()
    df["year"] = df["date"].dt.year
    df = df.join(liq, on=["stock_id", "year"])
    df = df[df["q"] >= 3]
    df = df[df.groupby("date")["r"].transform("size") >= 2]
    df["H"] = df["H"].astype(float)
    return df[["date", "stock_id", "r", "lag", "H"]].sort_values(["date", "stock_id"]).reset_index(drop=True)


def s3_signals(frames: dict, calendar: pd.DatetimeIndex, start=OOS_START, end=OOS_END) -> dict:
    """S3a／S3b 訊號（gonogo 的 date, stock_id, position）。只用訊號日收盤以前的資訊。

    訊號日 = 持有日（報酬日）的前一個市場交易日；持有日落在 [start, end]。
    合格 = 持有年度流動性 Q3~Q5 且訊號日未漲跌停。S3b 的平均取當日全部合格股票（含 H=0），
    只對 H=1 的股票建倉。
    """
    liq = liquidity_quintiles(frames).set_index(["stock_id", "year"])["q"]
    parts = []
    for sid, f in frames.items():
        r = f["r"].dropna()
        if r.empty:
            continue
        vol = r.rolling(60, min_periods=50).std()
        thr = vol.expanding(min_periods=500).quantile(2 / 3)
        d = pd.DataFrame({"r": r, "H": (vol > thr).where(thr.notna() & vol.notna()), "limit": f["limit"].reindex(r.index)})
        d["stock_id"] = sid
        parts.append(d.dropna(subset=["H"]))
    df = pd.concat(parts).rename_axis("date").reset_index()
    pos = calendar.get_indexer(df["date"])
    df = df[(pos >= 0) & (pos < len(calendar) - 1)]
    df = df.assign(hold=calendar[calendar.get_indexer(df["date"]) + 1])
    df = df[(df["hold"] >= pd.Timestamp(start)) & (df["hold"] <= pd.Timestamp(end))]
    df = df.assign(year=df["hold"].dt.year).join(liq, on=["stock_id", "year"])
    df = df[(df["q"] >= 3) & ~df["limit"].astype(bool)]
    dev = df["r"] - df.groupby("date")["r"].transform("mean")
    high = df["H"].astype(bool)
    out = {}
    for name, position in (("s3a", -np.sign(df["r"])), ("s3b", -dev)):
        t = df.loc[high, ["date", "stock_id"]].assign(position=position[high])
        out[name] = t[t["position"] != 0].sort_values(["date", "stock_id"]).reset_index(drop=True)
    return out


def load_frames(data_dir: Path, stock_ids, listing: pd.DataFrame | None, actions: pd.DataFrame | None, draft: bool = False):
    """讀一個快照目錄（R11）。回傳 (frames, calendar, 因查無掛牌日而剔除的代號)。"""
    if not draft and (listing is None or actions is None):
        raise ValueError("缺 listing 或 actions：登記規格要求 R3、R5，試跑請明確給 draft=True")
    ids = [s for s in sorted(stock_ids) if in_universe(s)]
    missing = [f"{k}_{s}.parquet" for s in ids for k in ("px", "dv") if not (data_dir / f"{k}_{s}.parquet").exists()]
    if missing and not draft:  # v1.2：缺檔即中止。抓到但沒有資料的股票應是空檔，不是沒有檔
        raise ValueError(f"快照缺 {len(missing)} 個檔案，例如 {missing[:5]}")
    ids = [s for s in ids if (data_dir / f"px_{s}.parquet").exists()]
    listed = None if listing is None else dict(zip(listing["stock_id"], listing["list_date"]))
    dropped = [] if listed is None else [s for s in ids if s not in listed]
    ids = [s for s in ids if s not in set(dropped)]
    raw = {s: pd.read_parquet(data_dir / f"px_{s}.parquet") for s in ids}
    traded = [pd.to_datetime(p.loc[p["Trading_Volume"] > 0, "date"]) for p in raw.values() if not p.empty]
    calendar = pd.DatetimeIndex(pd.concat(traded).unique()).sort_values()
    frames = {}
    for s in ids:
        if raw[s].empty:
            continue
        dv = pd.read_parquet(data_dir / f"dv_{s}.parquet")
        act = None if actions is None else actions[actions["stock_id"] == s]
        f = stock_frame(raw[s], dv, calendar, None if listed is None else listed[s], act)
        if not f.empty:
            frames[s] = f
    return frames, calendar, dropped


def _demeaned(df: pd.DataFrame) -> pd.DataFrame:
    m = df[["r", "lag", "H"]].assign(HL=df["H"] * df["lag"])
    return m - m.groupby(df["date"]).transform("mean")


def _theta_t(xx: np.ndarray, xy: np.ndarray, n: int) -> tuple[float, float]:
    """由逐日交叉乘積算 θ=β1+β3 與日期分群 t（小樣本校正同 statsmodels）。xx:(T,3,3) xy:(T,3)"""
    A = np.linalg.inv(xx.sum(0))
    b = A @ xy.sum(0)
    g = xy - xx @ b
    G, k = len(xy), 3
    V = A @ (g.T @ g) @ A * G / (G - 1) * (n - 1) / (n - k)
    c = np.array([1.0, 0.0, 1.0])
    theta = float(c @ b)
    return theta, theta / float(np.sqrt(c @ V @ c))


def evaluate(sample: pd.DataFrame, calendar: pd.DatetimeIndex, start=OOS_START, end=OOS_END,
             n_sim: int = N_SIM, seed: int = SEED) -> dict:
    """H1 判定、Newey-West 參考值與負對照。樣本外期間未完整前拒絕執行（只看一次）。"""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end >= OOS_START and calendar.max() < pd.Timestamp("2029-12-28"):
        raise ValueError("樣本外資料未完整，依預先登記不得計算任何假說統計量")
    df = sample[(sample["date"] >= start) & (sample["date"] <= end)].reset_index(drop=True)
    m = _demeaned(df)
    X, y = m[["lag", "H", "HL"]].to_numpy(), m["r"].to_numpy()
    days, first = np.unique(df["date"].to_numpy(), return_index=True)
    xx = np.add.reduceat(X[:, :, None] * X[:, None, :], first, axis=0)
    xy = np.add.reduceat(X * y[:, None], first, axis=0)
    theta, t = _theta_t(xx, xy, len(df))

    codes = np.repeat(np.arange(len(days)), np.diff(np.append(first, len(df))))
    nw = {}
    for lags in (5, 20):
        res = sm.OLS(y, X).fit(cov_type="hac-groupsum", cov_kwds={"time": codes, "maxlags": lags})
        nw[lags] = round(float(np.squeeze(res.t_test([1, 0, 1]).tvalue)), 3)

    # 負對照：整個交易日翻號；r 用當日符號，lag 與 H×lag 用前一交易日符號，H 不變
    pos = calendar.get_indexer(pd.DatetimeIndex(days))
    assert (pos > 0).all()
    rng = np.random.default_rng(seed)
    below = 0
    for _ in range(n_sim):
        s = rng.choice([-1.0, 1.0], size=len(calendar))
        d = np.ones((len(days), 3))
        d[:, 0] = d[:, 2] = s[pos - 1]
        below += _theta_t(xx * d[:, :, None] * d[:, None, :], xy * d * s[pos][:, None], len(df))[1] <= t
    p_null = (1 + below) / (n_sim + 1)
    p_one = float(stats.norm.cdf(t))
    return {
        "theta": theta, "t_cluster": t, "p_one_sided": p_one, "p_null": p_null, "t_newey_west": nw,
        "n": int(len(df)), "days": int(len(days)),
        "replicated": bool(theta < 0 and t < -1.645 and p_one < 0.05 and p_null < 0.05),
    }
