"""台股日頻訊號的 go/no-go 檢定。

用法：
  python gonogo.py 訊號.csv 判準.json [--name 名稱] [--log 試驗紀錄.jsonl] [--data-dir 快照目錄]
  --data-dir 用於預先登記 S3：讀 oos_fetch.py 的快照，且不套用報酬筆數門檻（R2）。

訊號 CSV 欄位：date, stock_id, position
  date     = 訊號日。部位只能用該日收盤（含）以前的資訊決定。
  position = 正值買進、負值放空，數值是相對權重。每日總曝險（絕對值合計）會正規化為 1。
  假設以訊號日收盤價成交，賺取下一個市場交易日的收盤到收盤報酬。
  當日沒有列出的股票視為部位 0；首尾訊號日之間沒有任何列的交易日視為空手。

成交限制（逐日模擬實際部位）：
  漲跌停以當日官方參考價判定：除權息日用除權息資料的漲跌停價，資料目錄有 actions.parquet 時，
  減資／分割／面額變更日用恢復買賣參考價（該日報酬也改用它計算）。
  當日沒成交的股票不能買賣；收盤鎖漲停不能買、鎖跌停不能賣。買不到的部分持有現金，
  賣不掉的部分續抱並承擔之後的報酬。股票此後再無成交（下市或長期停牌）時，多方部位
  按 delist_loss 認列損失，空方不認列獲利。另跑一次「延後一個交易日成交」作為獨立關卡。
  訊號結束後若還有賣不掉的部位，會繼續模擬到賣掉、下市或資料結束為止。

報酬與避險：
  超過 25% 而在研究資料中被刪除的單日報酬，持股時改用「收盤價／當日參考價 - 1」計算；
  這個值仍超過 25% 時視為可疑，只認虧損、不認獲利，並記入剔除權重。
  漲跌欄為 0、又沒有研究資料報酬，而收盤價比上一個成交日跳動超過 10.5% 時（沒有參考價可用，
  多為長期停牌復牌，也可能是面額分割），用兩個收盤價的變動，同樣視為可疑。
  「有部位天數」只計訊號期內、訊號要的部位確實持有的日子；訊號結束後續抱的日子不算。
  分期穩定的年份比例涵蓋全部期間：部位天數不足 60 的年份依序併入相鄰年份。
  避險以指數期貨計：持有部位的每一天都承擔 -beta × 大盤報酬（含停牌日），
  成本只按避險名目金額的變動收取（單邊 = hedge_roundtrip 的一半），未計期貨換月。

結果怎麼用：no-go 用來淘汰訊號；go 只代表可以進入人工審查。關卡擋不住刻意構造的訊號
（併組後藏住的虧損年、幾乎沒有實際曝險卻算有部位的日子、少數下注加填充），報告列出必看項目。
放空訊號的 no-go 可能誤擋：沒有參考價的向上跳動（減資等）一律算成空方虧損。

本工具無法檢查訊號本身有沒有用到未來資訊，這要靠產生訊號的人保證。
結束碼：0 = go，1 = no-go。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import fetch_tw
from fetch_tw import load_market, load_returns
from tw_pricelimit import CUT, limit_prices, tick_size
from tw_reversal_robust import CRISES

ROOT = Path(__file__).parent
DIR = ROOT / "data" / "tw"
LABELS = None  # 流動性標籤；None = ROOT/output/tw_liquidity_labels.csv
OUT = ROOT / "output" / "gonogo"
TAX, COMMISSION, SHORT_FEE = 0.003, 0.001425, 0.0008
SUSPECT_RET = 0.25  # 參考價報酬超過此值（漲跌幅上限 10%）視為可疑
JUMP_RET = 0.105  # 沒有參考價時，收盤價跳動超過漲跌幅上限視為可疑
YEAR_DAYS = 60  # 分期穩定的每一組至少要有這麼多部位天數

REQUIRED = [
    "commission_multiplier", "borrow_rate_annual", "spread_ticks", "hedge", "hedge_roundtrip",
    "split_date", "min_days", "max_dropped_share", "min_net_t", "min_positive_year_share",
    "n_sim", "null_alpha", "family_alpha", "seed", "delist_loss",
]


class Market:
    """一次載入、可重複檢定多個訊號。矩陣皆為 (交易日, 股票)。"""

    def __init__(self) -> None:
        rets, _ = load_returns(True)
        mkt = np.expm1(load_market())
        R = np.expm1(rets).reindex(mkt.index)
        # 截至前一日的 250 日滾動 beta（與 tw_cost_model 相同）
        beta = (R.rolling(250, min_periods=120).cov(mkt)
                / mkt.rolling(250, min_periods=120).var().to_numpy()[:, None]).shift(1)
        self.dates = mkt.index
        self.sids = pd.Index(R.columns)
        self.R, self.beta, self.m = R.to_numpy(), beta.to_numpy(), mkt.to_numpy()

        shape = (len(self.dates), len(self.sids))
        price = np.full(shape, np.nan)
        ref_ret = np.full(shape, np.nan)  # 收盤價相對當日參考價（已反映除權息、減資）的報酬
        jump = np.full(shape, np.nan)  # 收盤價相對上一個成交日收盤價的變動
        flat = np.zeros(shape, dtype=bool)  # 漲跌欄為 0
        self.traded, self.up, self.down = (np.zeros(shape, dtype=bool) for _ in range(3))
        self.last = np.full(len(self.sids), -1)  # 最後一個有成交的交易日
        action_ret = np.full(shape, np.nan)  # 事件日用恢復買賣參考價算的報酬
        acts = pd.read_parquet(DIR / "actions.parquet") if (DIR / "actions.parquet").exists() else None
        for j, sid in enumerate(self.sids):
            px = pd.read_parquet(DIR / f"px_{sid}.parquet", columns=["date", "close", "spread", "Trading_Volume"])
            px = px[(px["Trading_Volume"] > 0) & (px["close"] > 0)]
            px = px.assign(date=pd.to_datetime(px["date"])).drop_duplicates("date").sort_values("date")
            px = px.assign(jump=px["close"] / px["close"].shift(1) - 1)
            i = self.dates.get_indexer(px["date"])
            px, i = px[i >= 0], i[i >= 0]
            if not len(px):
                continue
            close = px["close"].to_numpy()
            prev = close - px["spread"].to_numpy()
            up, dn = limit_prices(prev, np.where(px["date"] >= CUT, 0.10, 0.07))
            price[i, j] = close
            ref_ret[i, j] = np.where(prev > 0, close / np.where(prev > 0, prev, 1.0) - 1, np.nan)
            jump[i, j] = px["jump"].to_numpy()
            flat[i, j] = px["spread"].to_numpy() == 0
            self.traded[i, j] = True
            self.up[i, j] = (prev > 0) & (np.abs(close - up) < 1e-6)
            self.down[i, j] = (prev > 0) & (np.abs(close - dn) < 1e-6)
            self.last[j] = i.max()

            def events(table):  # 事件日停牌者，套用到事件日起第一個成交日
                for row in table.sort_values("date").itertuples():
                    k = px["date"].searchsorted(pd.Timestamp(row.date))
                    if 0 < k < len(px):
                        yield int(i[k]), float(close[k]), row

            if (DIR / f"dv_{sid}.parquet").exists():
                dv = pd.read_parquet(DIR / f"dv_{sid}.parquet")
                if not dv.empty:
                    for t, c_t, row in events(dv):
                        hi, lo = getattr(row, "max_price", 0), getattr(row, "min_price", 0)
                        if hi > 0 and lo > 0:
                            self.up[t, j], self.down[t, j] = abs(c_t - hi) < 1e-6, abs(c_t - lo) < 1e-6
            if acts is not None:
                for t, c_t, row in events(acts[acts["stock_id"] == sid]):
                    if row.ref_price > 0:
                        u, d = limit_prices(np.array([row.ref_price]), np.array([0.10 if self.dates[t] >= CUT else 0.07]))
                        self.up[t, j], self.down[t, j] = abs(c_t - u[0]) < 1e-6, abs(c_t - d[0]) < 1e-6
                        action_ret[t, j] = c_t / row.ref_price - 1
        # V：持股損益用的報酬。研究資料刪掉的大幅報酬（多半是復牌跳空）用參考價報酬補回
        fill = ~np.isfinite(self.R) & self.traded & np.isfinite(ref_ret)
        self.V = np.where(fill, ref_ret, self.R)
        # 漲跌欄為 0 時參考價報酬會算成 0，大幅跳動改用前後收盤價
        no_ref = ~np.isfinite(self.R) & flat & (np.abs(np.nan_to_num(jump)) > JUMP_RET)
        self.V = np.where(no_ref, jump, self.V)
        self.suspect = (fill & (np.abs(np.nan_to_num(ref_ret)) > SUSPECT_RET)) | no_ref
        acted = np.isfinite(action_ret)
        self.V = np.where(acted, action_ret, self.V)
        self.suspect = np.where(acted, np.abs(np.nan_to_num(action_ret)) > SUSPECT_RET, self.suspect)
        self.price = pd.DataFrame(price).ffill().to_numpy()
        self.beta_filled = pd.DataFrame(self.beta).ffill().to_numpy()  # 停牌中續抱的部位沿用最後的 beta

        # 流動性五分位（依前一年成交金額，無未來資訊）；0 = 沒有標籤
        liq = pd.read_csv(LABELS or ROOT / "output" / "tw_liquidity_labels.csv", dtype={"stock_id": str})
        q = liq.pivot(index="year", columns="stock_id", values="q")
        self.q = q.reindex(index=self.dates.year, columns=self.sids).fillna(0).to_numpy().astype(int)


def nw_t(x: np.ndarray) -> float:
    if len(x) < 30 or np.std(x) == 0:
        return 0.0
    res = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return float(res.tvalues[0])


def bp(x) -> float:
    return round(1e4 * float(x), 2)


CEASED_GAP = 20  # 距資料末端超過這麼多交易日仍無成交，視為不再交易


def blocked(mkt: Market, t: int, d: np.ndarray) -> np.ndarray:
    """第 t 日無法成交的股票：d 是想交易的數量（正 = 買）。"""
    return (~mkt.traded[t] & (d != 0)) | ((d > 0) & mkt.up[t]) | ((d < 0) & mkt.down[t])


def simulate(mkt: Market, target: np.ndarray, t0: int, c: dict) -> dict:
    """target[i] 是第 t0+i 個交易日收盤想持有的權重，之後一律為 0。回傳實際部位與每日損益。

    訊號結束後仍有賣不掉的部位時繼續模擬，直到清空或資料結束。
    """
    n, n_stocks = len(target), len(mkt.sids)
    held = np.zeros(n_stocks)
    W, gross, cost = [], [], []
    blocked_w = unpriced_w = delisted_w = 0.0
    hedge = 0.0  # 避險名目金額（相對資金）
    comm = COMMISSION * c["commission_multiplier"]
    ceased = mkt.last < len(mkt.dates) - 1 - CEASED_GAP
    i = 0
    while t0 + i < len(mkt.dates) - 1 and (i < n or held.any() or hedge != 0):
        t = t0 + i
        goal = target[i] if i < n else np.zeros(n_stocks)
        # 賣不掉的部位占用資金，其餘目標等比例縮小，總曝險不超過 1。
        # 縮小後可能出現新的賣不掉部位（停牌、跌停），所以反覆算到不再變動
        want = goal.copy()
        stuck = blocked(mkt, t, want - held)
        while True:
            frozen, free = np.abs(held[stuck]).sum(), np.abs(goal[~stuck]).sum()
            if frozen + free <= 1 + 1e-12 or free == 0:
                break
            want = goal * max(0.0, 1 - frozen) / free
            again = stuck | blocked(mkt, t, want - held)
            if (again == stuck).all():
                break
            stuck = again
        new = np.where(stuck, held, want)
        blocked_w += np.abs(goal - held)[stuck].sum()
        delta = new - held
        with np.errstate(invalid="ignore", divide="ignore"):
            half = np.nan_to_num(c["spread_ticks"] * tick_size(mkt.price[t]) / mkt.price[t] / 2)
        buys, sells = np.clip(delta, 0, None), np.clip(-delta, 0, None)
        new_short = np.clip(np.clip(-new, 0, None) - np.clip(-held, 0, None), 0, None)
        day_cost = (buys * (comm + half) + sells * (comm + half + TAX) + new_short * SHORT_FEE).sum()
        day_cost += np.clip(-new, 0, None).sum() * c["borrow_rate_annual"] / 252
        held = new
        W.append(held)

        j = np.flatnonzero(held)
        beta = np.nan_to_num(mkt.beta_filled[t + 1, j], nan=1.0)
        if c["hedge"]:
            target_hedge = float(held[j] @ beta)
            day_cost += abs(target_hedge - hedge) * c["hedge_roundtrip"] / 2
            hedge = target_hedge
        cost.append(day_cost)
        if not len(j):
            gross.append(0.0)
            i += 1
            continue
        w = held[j]
        r = mkt.V[t + 1, j]
        traded = mkt.traded[t + 1, j]
        suspect = mkt.suspect[t + 1, j]
        unpriced_w += np.abs(w[suspect | (traded & ~np.isfinite(r))]).sum()
        r = np.nan_to_num(r)
        r = np.where(suspect & (w * r > 0), 0.0, r)  # 可疑報酬只認虧損
        if c["hedge"]:
            r = r - beta * mkt.m[t + 1]  # 期貨每天都在，停牌日也一樣
        gone = ceased[j] & (mkt.last[j] == t)
        if gone.any():
            r = np.where(gone, np.where(w > 0, -c["delist_loss"], 0.0), r)
            delisted_w += np.abs(w[gone]).sum()
            held = held.copy()
            held[j[gone]] = 0.0
        gross.append(float(w @ r))
        i += 1
    W, gross, cost = np.array(W), np.array(gross), np.array(cost)
    return {"W": W, "gross": gross, "cost": cost, "net": gross - cost,
            # 想出場而出不掉的部位；資料結束時本來就要續抱的不算
            "end_w": 0.0 if goal.any() else float(np.abs(held).sum()),
            "blocked_w": blocked_w, "unpriced_w": unpriced_w, "delisted_w": delisted_w}


def year_groups(series: pd.Series, active: np.ndarray) -> dict:
    """依年份順序分組平均淨報酬；部位天數不足 YEAR_DAYS 的年份併入後一年，最後的零頭併入前一組。"""
    days = pd.Series(active, index=series.index).groupby(series.index.year).sum()
    groups, cur, n = [], [], 0
    for year, d in days.items():
        cur.append(int(year))
        n += d
        if n >= YEAR_DAYS:
            groups.append(cur)
            cur, n = [], 0
    if cur:
        if groups:
            groups[-1] += cur
        else:
            groups.append(cur)
    return {str(g[0]) if len(g) == 1 else f"{g[0]}~{g[-1]}": bp(series[series.index.year.isin(g)].mean())
            for g in groups}


def evaluate(mkt: Market, signal: pd.DataFrame, c: dict) -> dict:
    missing = [k for k in REQUIRED if k not in c]
    if missing:
        raise ValueError(f"判準檔缺少欄位：{missing}")
    s = signal[["date", "stock_id", "position"]].copy()
    s["date"] = pd.to_datetime(s["date"])
    s["stock_id"] = s["stock_id"].astype(str)
    s = s[s["position"].notna() & (s["position"] != 0)]
    if s.empty:
        raise ValueError("訊號沒有任何非零部位")
    if s.duplicated(["date", "stock_id"]).any():
        raise ValueError("同一日同一股票有重複列")
    s["t"] = mkt.dates.get_indexer(s["date"])
    if (s["t"] < 0).any():
        bad = s.loc[s["t"] < 0, "date"].iloc[:3].dt.date.tolist()
        raise ValueError(f"訊號日不是市場交易日，例如 {bad}")
    s = s[s["t"] < len(mkt.dates) - 1]
    if s.empty:
        raise ValueError("沒有任何可計算的部位")
    # 先用全部輸入列正規化，之後剔除的權重就是現金，不分給其他股票
    s["w"] = s["position"] / s.groupby("t")["position"].transform(lambda x: x.abs().sum())
    total_w = s["w"].abs().sum()
    s["j"] = mkt.sids.get_indexer(s["stock_id"])
    known = s["j"] >= 0
    if c["hedge"]:  # beta 只用前一日以前的資料，訊號日當下就知道有沒有
        known &= np.isfinite(mkt.beta[s["t"].to_numpy() + 1, s["j"].to_numpy().clip(0)])
    no_data_w = s.loc[~known, "w"].abs().sum()
    s = s[known]
    if s.empty:
        raise ValueError("沒有任何可計算的部位")

    t0 = int(s["t"].min())
    n_days = min(int(s["t"].max()) + 2, len(mkt.dates) - 1) - t0  # 含出場日
    target = np.zeros((n_days, len(mkt.sids)))
    target[s["t"].to_numpy() - t0, s["j"].to_numpy()] = s["w"].to_numpy()
    sim = simulate(mkt, target, t0, c)
    late = simulate(mkt, np.vstack([np.zeros(len(mkt.sids)), target]), t0, c)

    gross, cost, net, W = sim["gross"], sim["cost"], sim["net"], sim["W"]
    n_days = len(net)  # 含訊號結束後賣不掉而續抱的日子
    day, j = np.nonzero(W)
    w, t = W[day, j], t0 + day
    n_sig = int(s["t"].max()) - t0 + 1
    active = np.zeros(n_days, dtype=bool)  # 訊號期內、訊號要的部位確實持有
    active[:n_sig] = (W[:n_sig] * target[:n_sig] != 0).any(axis=1)
    dates = mkt.dates[t0 + 1:t0 + n_days + 1]  # 報酬日
    series = pd.Series(net, index=dates)

    crisis = np.zeros(len(series), dtype=bool)
    for a, b in CRISES:
        crisis |= (dates >= a) & (dates <= b)
    before, after = series[dates < c["split_date"]], series[dates >= c["split_date"]]
    years = year_groups(series, active)
    top_n = max(1, int(np.ceil(active.sum() / 100)))  # 損益集中度：部位天數的 1%
    ranked = np.sort(net)
    top_sum, total = ranked[-top_n:].sum(), ranked.sum()
    pos_share = float(np.mean([v > 0 for v in years.values()])) if years else 0.0

    # 負對照：同一天、同一流動性組內隨機換成可成交的股票，保留部位大小與多空；比較成本前報酬
    rng = np.random.default_rng(c["seed"])
    span = slice(t0, t0 + n_days)
    nxt = slice(t0 + 1, t0 + n_days + 1)
    ok = np.isfinite(mkt.V[nxt]) & ~mkt.suspect[nxt] & mkt.traded[span] & ~mkt.up[span] & ~mkt.down[span]
    if c["hedge"]:
        ok &= np.isfinite(mkt.beta[nxt])
    d_i, s_i = np.nonzero(ok)
    key = d_i * 6 + mkt.q[nxt][d_i, s_i]
    order = np.argsort(key, kind="stable")
    d_i, s_i, key = d_i[order], s_i[order], key[order]
    pool = mkt.V[t0 + 1 + d_i, s_i]
    if c["hedge"]:
        pool = pool - mkt.beta[t0 + 1 + d_i, s_i] * mkt.m[t0 + 1 + d_i]
    size = np.bincount(key, minlength=n_days * 6)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    pk = day * 6 + mkt.q[t + 1, j]
    have = size[pk] > 0
    day_n, w_n, pk = day[have], w[have], pk[have]
    null = np.empty(c["n_sim"])
    for k in range(c["n_sim"]):
        idx = start[pk] + (rng.random(len(pk)) * size[pk]).astype(int)
        null[k] = np.bincount(day_n, weights=w_n * pool[idx], minlength=n_days).mean()
    null_p = float((1 + (null >= gross.mean()).sum()) / (1 + c["n_sim"])) if len(pk) else 1.0

    net_t = nw_t(net)
    r_pos = np.nan_to_num(mkt.V[t + 1, j] - (mkt.beta_filled[t + 1, j] * mkt.m[t + 1] if c["hedge"] else 0))
    exposure = np.abs(W[:n_sig]).sum(axis=1)[active[:n_sig]]  # 有部位日的實際總曝險
    return {
        "has_short": bool((s["w"] < 0).any()),
        "net_bp_by_calendar_year": {str(y): [bp(g.mean()), int(active[series.index.year == y].sum())]
                                    for y, g in series.groupby(series.index.year)},
        "exposure_median": round(float(np.median(exposure)), 4) if len(exposure) else 0.0,
        "low_exposure_days": int((exposure < 0.5).sum()),
        "period": [str(dates[0].date()), str(dates[-1].date())],
        "n_days": int(n_days),
        "active_days": int(active.sum()),
        "n_position_days": int(len(w)),
        "dropped_share": round(float((no_data_w + sim["unpriced_w"]) / total_w), 4),
        "blocked_share": round(float(sim["blocked_w"] / total_w), 4),
        "delisted_weight": round(float(sim["delisted_w"]), 4),
        "unsold_at_end": round(sim["end_w"], 4),
        "gross_bp_per_day": bp(gross.mean()),
        "gross_bp_per_position": bp(np.mean(np.sign(w) * r_pos)) if len(w) else 0.0,
        "cost_bp_per_day": bp(cost.mean()),
        "net_bp_per_day": bp(net.mean()),
        "net_delayed_bp_per_day": bp(late["net"].mean()),
        "net_t": round(net_t, 2),
        "net_p_one_sided": float(stats.norm.sf(net_t)),
        "net_before_split_bp": bp(before.mean()) if len(before) else None,
        "net_after_split_bp": bp(after.mean()) if len(after) else None,
        "net_excl_crises_bp": bp(series[~crisis].mean()),
        "positive_year_share": round(pos_share, 3),
        "net_bp_by_year": years,
        "top_days": top_n,
        "top_days_share": round(float(top_sum / total), 3) if total > 0 else None,
        "net_excl_top_days_bp": bp(ranked[:-top_n].mean()) if len(ranked) > top_n else 0.0,
        "null_p": round(null_p, 4),
    }


def record_trial(log: Path, key: str, name: str, p: float) -> int:
    """累計試過的不同（訊號, 判準）組合數。同一組重跑不增加。"""
    trials = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            trials[r["key"]] = r
    if key not in trials:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "name": name, "p": p}, ensure_ascii=False) + "\n")
        trials[key] = None
    return len(trials)


def gates(r: dict, c: dict, n_trials: int) -> list[tuple[str, bool, str]]:
    adj = min(1.0, r["net_p_one_sided"] * n_trials)
    before, after = r["net_before_split_bp"], r["net_after_split_bp"]
    return [
        ("資料足夠", r["active_days"] >= c["min_days"] and r["dropped_share"] <= c["max_dropped_share"],
         f"訊號期內有部位 {r['active_days']} 天（需 >= {c['min_days']}），剔除權重 {r['dropped_share']:.2%}（需 <= {c['max_dropped_share']:.0%}）"),
        ("扣成本後淨報酬", r["net_bp_per_day"] > 0 and r["net_t"] >= c["min_net_t"],
         f"每日 {r['net_bp_per_day']} bp，t={r['net_t']}（需 > 0 且 t >= {c['min_net_t']}）"),
        ("延後一日成交", r["net_delayed_bp_per_day"] > 0,
         f"每日 {r['net_delayed_bp_per_day']} bp（需 > 0）；因漲跌停或沒成交而未成交的權重 {r['blocked_share']:.1%}"),
        ("分期穩定", before is not None and after is not None and before > 0 and after > 0
         and r["positive_year_share"] >= c["min_positive_year_share"],
         f"{c['split_date']} 前 {before} bp、後 {after} bp，正報酬年份 {r['positive_year_share']:.0%}（需兩段皆正且 >= {c['min_positive_year_share']:.0%}）"),
        ("剔除危機期", r["net_excl_crises_bp"] > 0, f"每日 {r['net_excl_crises_bp']} bp（需 > 0）"),
        ("負對照（隨機換股）", r["null_p"] <= c["null_alpha"], f"p={r['null_p']}（需 <= {c['null_alpha']}）"),
        ("多重檢定", adj <= c["family_alpha"],
         f"累計試驗 {n_trials} 個，Bonferroni 校正後 p={adj:.4g}（需 <= {c['family_alpha']}）"),
    ]


def run(mkt: Market, signal: pd.DataFrame, c: dict, name: str, log: Path) -> dict:
    r = evaluate(mkt, signal, c)
    canon = signal[["date", "stock_id", "position"]].astype(str).sort_values(["date", "stock_id"]).to_csv(index=False)
    key = hashlib.sha256((canon + json.dumps(c, sort_keys=True)).encode()).hexdigest()[:16]
    n_trials = record_trial(log, key, name, r["net_p_one_sided"])
    g = gates(r, c, n_trials)
    failed = [n for n, ok, _ in g if not ok]
    r.update(name=name, key=key, n_trials=n_trials, verdict="no-go" if failed else "go",
             failed_gates=failed, gates=[{"gate": n, "pass": bool(ok), "detail": d} for n, ok, d in g], criteria=c)
    return r


def report(r: dict) -> str:
    lines = [
        f"# {r['name']}：{r['verdict'].upper()}" + ("（僅代表可進入人工審查）" if r["verdict"] == "go" else ""),
        "",
        "卡在：" + "、".join(r["failed_gates"]) if r["failed_gates"] else "全部關卡通過。",
        "",
        "| 關卡 | 結果 | 內容 |",
        "|---|---|---|",
        *[f"| {g['gate']} | {'通過' if g['pass'] else '**未通過**'} | {g['detail']} |" for g in r["gates"]],
        "",
        f"期間 {r['period'][0]} ~ {r['period'][1]}，部位日數 {r['n_position_days']}，下市認列損失的權重 {r['delisted_weight']}，資料結束時仍賣不掉的權重 {r['unsold_at_end']}。"
        f"每日成本前 {r['gross_bp_per_day']} bp、成本 {r['cost_bp_per_day']} bp、淨 {r['net_bp_per_day']} bp（總曝險 = 1）。",
        "",
        f"集中度（不是關卡）：最好的 {r['top_days']} 天（部位天數的 1%）"
        + (f"占全期淨損益 {r['top_days_share']:.0%}" if r["top_days_share"] is not None else "（全期淨損益不為正，不算占比）")
        + f"，拿掉後每日淨 {r['net_excl_top_days_bp']} bp。",
        "",
        "## 怎麼用這份結果",
        "",
        "no-go 用來淘汰。go 只代表可以進入人工審查，不代表訊號有效、可以實盤，也不是投資建議。",
        *(["", "這個訊號有放空部位：減資等向上跳動一律算成空方虧損，no-go 可能是誤擋，淘汰前請核對虧損來源。"]
          if r["has_short"] and r["verdict"] == "no-go" else []),
        "",
        "人工審查必看：",
        "",
        f"1. **逐年損益**（下表）。「分期穩定」關卡會把天數少的年份併組，虧損年可能被藏住。",
        f"2. **實際曝險**：有部位日的曝險中位數 {r['exposure_median']:.0%}，低於 50% 的有 {r['low_exposure_days']} 天。"
        "天數門檻不看曝險大小與多空方向。",
        "3. **損益集中度**（上面那一行）。少數下注、其他天大量持股填滿的訊號仍會過關，這個數字也不一定分得出來。",
        "4. **訊號有沒有用到未來資訊**：不在檢查範圍。",
        "",
        "| 年份 | 每日淨（bp） | 部位天數 |",
        "|---|---|---|",
        *[f"| {y} | {v} | {d} |" for y, (v, d) in r["net_bp_by_calendar_year"].items()],
        "",
        "另未計：平盤下放空限制、券源、市場衝擊；下市損失是假設值。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="台股日頻訊號 go/no-go")
    ap.add_argument("signal", type=Path)
    ap.add_argument("criteria", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--log", type=Path, default=OUT / "trials.jsonl")
    ap.add_argument("--data-dir", type=Path)
    a = ap.parse_args()
    if a.data_dir:
        global DIR, LABELS
        DIR = fetch_tw.DIR = a.data_dir
        LABELS = a.data_dir / "liquidity_labels.csv"
        fetch_tw.MIN_OBS = 1
    signal = pd.read_csv(a.signal, dtype={"stock_id": str})
    c = json.loads(a.criteria.read_text(encoding="utf-8"))
    name = a.name or a.signal.stem
    r = run(Market(), signal, c, name, a.log)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    md = report(r)
    (OUT / f"{name}.md").write_text(md, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    sys.exit(0 if r["verdict"] == "go" else 1)


if __name__ == "__main__":
    main()
