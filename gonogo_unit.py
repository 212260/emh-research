"""gonogo.py 的定向案例：用手造的小市場逐項核對計算結果，再故意弄壞程式，確認案例抓得到。

  python gonogo_unit.py            跑定向案例
  python gonogo_unit.py --mutate   逐一弄壞 gonogo.py，列出沒被抓到的改法
"""
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
BASE = {
    "commission_multiplier": 0.0, "borrow_rate_annual": 0.0, "spread_ticks": 0, "hedge": False,
    "hedge_roundtrip": 0.0, "split_date": "2015-01-01", "min_days": 500, "max_dropped_share": 0.02,
    "min_net_t": 2.0, "min_positive_year_share": 0.75, "n_sim": 200, "null_alpha": 0.05,
    "family_alpha": 0.05, "seed": 42, "delist_loss": 1.0,
}
PRICE = 100.0  # 升降單位 0.5，半價差 = 0.25%


def market(g, days: int = 60, stocks: int = 3, dates=None):
    """每天都成交、不動、beta=1 的市場；各案例再改需要的格子。"""
    m = g.Market.__new__(g.Market)
    m.dates = pd.bdate_range("2020-01-01", periods=days) if dates is None else dates
    days = len(m.dates)
    m.sids = pd.Index([f"{1000 + k}" for k in range(stocks)])
    shape = (days, stocks)
    m.R, m.V = np.zeros(shape), np.zeros(shape)
    m.beta, m.beta_filled = np.ones(shape), np.ones(shape)
    m.m = np.zeros(days)
    m.price = np.full(shape, PRICE)
    m.traded = np.ones(shape, dtype=bool)
    m.up, m.down, m.suspect = (np.zeros(shape, dtype=bool) for _ in range(3))
    m.last = np.full(stocks, days - 1)
    m.q = np.full(shape, 5)
    return m


def target(m, rows: list[dict]) -> np.ndarray:
    out = np.zeros((len(rows), len(m.sids)))
    for i, r in enumerate(rows):
        for j, w in r.items():
            out[i, j] = w
    return out


def near(a, b) -> bool:
    return bool(np.allclose(a, b, atol=1e-9, rtol=0))


def case_commission_tax(g):
    m = market(g)
    s = g.simulate(m, target(m, [{0: 1.0}, {0: 1.0}]), 0, {**BASE, "commission_multiplier": 1.0})
    return near(s["cost"].sum(), 2 * g.COMMISSION + g.TAX) and s["cost"][1] == 0


def case_spread(g):
    m = market(g)
    s = g.simulate(m, target(m, [{0: 1.0}]), 0, {**BASE, "spread_ticks": 1})
    return near(s["cost"].sum(), 0.0025 * 2 + g.TAX)


def case_short_costs(g):
    m = market(g)
    s = g.simulate(m, target(m, [{0: -1.0}, {0: -1.0}]), 0, {**BASE, "borrow_rate_annual": 0.252})
    return near(s["cost"].sum(), g.SHORT_FEE + g.TAX + 2 * 0.001)


def case_limit_up_blocks_buy(g):
    m = market(g)
    m.up[0, 0] = True
    m.V[1, 0] = 0.05
    s = g.simulate(m, target(m, [{0: 1.0}]), 0, BASE)
    return s["W"][0, 0] == 0 and s["gross"].sum() == 0 and near(s["blocked_w"], 1.0)


def case_limit_down_blocks_sell(g):
    m = market(g)
    m.down[1, 0] = True
    m.V[2, 0] = -0.07
    s = g.simulate(m, target(m, [{0: 1.0}]), 0, BASE)
    return s["W"][1, 0] == 1 and near(s["gross"].sum(), -0.07) and s["end_w"] == 0


def case_halt_blocks_sell(g):
    m = market(g)
    m.traded[1, 0] = False
    s = g.simulate(m, target(m, [{0: 1.0}]), 0, BASE)
    return s["W"][1, 0] == 1 and s["W"][2, 0] == 0


def case_runs_past_signal_end(g):
    """訊號結束後停牌 20 天，復牌大跌 80%：虧損要算到。"""
    m = market(g)
    m.traded[1:21, 0] = False
    m.V[21, 0] = -0.8
    s = g.simulate(m, target(m, [{0: 1.0}]), 0, BASE)
    short = market(g, days=3)
    still_open = g.simulate(short, target(short, [{0: 1.0}, {0: 1.0}]), 0, BASE)
    locked = market(g, days=10)
    locked.down[1:, 0] = True
    stuck = g.simulate(locked, target(locked, [{0: 1.0}]), 0, BASE)
    return (near(s["gross"].sum(), -0.8) and s["W"][20, 0] == 1 and s["end_w"] == 0
            and still_open["end_w"] == 0 and near(stuck["end_w"], 1.0))


def case_scaling_keeps_halted(g):
    """持有 A、B 各半；次日 A 鎖跌停、B 停牌、想換成 C：B 不能被縮掉，總曝險不超過 1。"""
    m = market(g)
    m.down[1, 0] = True
    m.traded[1, 1] = False
    s = g.simulate(m, target(m, [{0: 0.5, 1: 0.5}, {1: 0.5, 2: 0.5}]), 0, BASE)
    return near(s["W"][1], [0.5, 0.5, 0.0]) and np.abs(s["W"]).sum(axis=1).max() <= 1 + 1e-9


def case_scaling_no_sell_at_limit_down(g):
    """A 鎖跌停占住一半；B 原本 0.5、目標 0.5，縮小時會變成賣出，但 B 也鎖跌停。"""
    m = market(g, stocks=4)
    m.down[1, 0] = m.down[1, 1] = True
    s = g.simulate(m, target(m, [{0: 0.5, 1: 0.5}, {1: 0.5, 2: 0.25, 3: 0.25}]), 0, BASE)
    return near(s["W"][1], [0.5, 0.5, 0.0, 0.0])


def case_scaling_fills_rest(g):
    """A 賣不掉占 0.5，其餘目標等比例縮到剩下的 0.5。"""
    m = market(g)
    m.down[1, 0] = True
    s = g.simulate(m, target(m, [{0: 0.5}, {1: 0.5, 2: 0.5}]), 0, BASE)
    return near(s["W"][1], [0.5, 0.25, 0.25])


def case_delist_loss(g):
    m = market(g)
    m.traded[1:, 0] = False
    m.last[0] = 0
    long = g.simulate(m, target(m, [{0: 1.0}, {0: 1.0}]), 0, {**BASE, "delist_loss": 0.6})
    short = g.simulate(m, target(m, [{0: -1.0}]), 0, {**BASE, "delist_loss": 0.6})
    return near(long["gross"].sum(), -0.6) and short["gross"].sum() == 0 and long["end_w"] == 0 and near(long["delisted_w"], 1.0)


def case_suspect_return(g):
    """可疑的大幅報酬：多方只認虧損、不認獲利。"""
    out = []
    for move in (3.0, -0.6):
        m = market(g)
        m.V[1, 0], m.suspect[1, 0] = move, True
        s = g.simulate(m, target(m, [{0: 1.0}]), 0, BASE)
        out.append(near(s["gross"].sum(), min(move, 0.0)) and near(s["unpriced_w"], 1.0))
    return all(out)


def case_hedge_return(g):
    """對沖報酬含停牌日：停牌那天只賠避險部位，復牌認個股跳空。"""
    m = market(g)
    m.traded[1, 0] = False
    m.m[1], m.m[2] = 0.02, 0.01
    m.V[2, 0] = -0.10
    m.beta_filled[:] = 1.5
    s = g.simulate(m, target(m, [{0: 1.0}]), 0, {**BASE, "hedge": True})
    return near(s["gross"][:2], [-0.03, -0.115])


def case_hedge_cost(g):
    """持股不動只在建倉、平倉收避險成本。"""
    m = market(g)
    s = g.simulate(m, target(m, [{0: 1.0}] * 10), 0, {**BASE, "hedge": True, "hedge_roundtrip": 0.001})
    trade = g.TAX  # 個股賣出證交稅
    return near(s["cost"].sum(), 0.001 + trade) and near(s["cost"][1:10], 0)


def case_hedge_cost_nets(g):
    """換股但 beta 總額不變：避險不用動。"""
    m = market(g)
    c = {**BASE, "hedge": True, "hedge_roundtrip": 0.001}
    s = g.simulate(m, target(m, [{0: 1.0}, {1: 1.0}]), 0, c)
    return near(s["cost"][1], g.TAX)


def frame(m, days, stock: int = 0, w: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame({"date": m.dates[list(days)], "stock_id": m.sids[stock], "position": w})


def case_delayed_gate(g):
    """只賺訊號日次日：延後一日後賺不到。"""
    m = market(g)
    m.R[11, 0] = m.V[11, 0] = 0.05
    r = g.evaluate(m, frame(m, [10]), BASE)
    return r["gross_bp_per_day"] > 0 and r["net_delayed_bp_per_day"] < 0


def long_market(g):
    m = market(g, dates=pd.bdate_range("2006-01-02", "2024-12-31"))
    return m, frame(m, range(0, len(m.dates) - 2))


def case_split_years_crisis(g):
    m, sig = long_market(g)
    d = m.dates
    ret = np.where(d < "2015-01-01", 0.001, 0.002)
    for a, b in g.CRISES:
        ret = np.where((d >= a) & (d <= b), -0.01, ret)
    ret = np.where(d.year == 2012, -0.001, ret)
    m.R[:, 0] = m.V[:, 0] = ret
    r = g.evaluate(m, sig, BASE)
    years = r["net_bp_by_year"]
    bad_years = sum(v <= 0 for v in years.values())
    return (r["net_before_split_bp"] < r["net_after_split_bp"] and r["net_excl_crises_bp"] > 10
            and r["net_excl_crises_bp"] > r["net_bp_per_day"] and bad_years >= 2
            and abs(r["positive_year_share"] - (1 - bad_years / len(years))) < 1e-3)


def case_null_same_bucket(g):
    """持有的股票與同組其他股票報酬相同：不管別組多差，隨機換股都換不出差異。"""
    m = market(g, stocks=10)
    m.q[:, 5:] = 1
    m.R[:, :5] = m.V[:, :5] = 0.01
    r = g.evaluate(m, frame(m, range(5, 40)), BASE)
    return r["null_p"] == 1.0


def case_multiple_testing(g):
    base = {"active_days": 5000, "dropped_share": 0.0, "blocked_share": 0.0, "net_bp_per_day": 10.0, "net_t": 2.5,
            "net_p_one_sided": 0.02, "net_delayed_bp_per_day": 5.0, "net_before_split_bp": 8.0,
            "net_after_split_bp": 8.0, "positive_year_share": 0.9, "net_excl_crises_bp": 9.0, "null_p": 0.01}
    one = [n for n, ok, _ in g.gates(base, BASE, 1) if not ok]
    five = [n for n, ok, _ in g.gates(base, BASE, 5) if not ok]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "t.jsonl"
        counts = [g.record_trial(log, k, k, 0.1) for k in ("a", "b", "a", "c")]
    return one == [] and five == ["多重檢定"] and counts == [1, 2, 2, 3]


def case_tail_days_not_counted(g):
    """訊號 3 天後鎖跌停續抱到資料結束：天數只算訊號期。"""
    m = market(g)
    m.down[6:, 0] = True
    r = g.evaluate(m, frame(m, range(5, 8)), BASE)
    return r["active_days"] == 3 and r["n_days"] > 40


def case_stuck_only_days_not_counted(g):
    """兩次訊號中間只剩賣不掉的舊部位：中間的日子不算。"""
    m = market(g)
    m.down[6:, 0] = True
    sig = pd.concat([frame(m, [5]), frame(m, [30], stock=1)])
    return g.evaluate(m, sig, BASE)["active_days"] == 1  # 第 30 日時資金仍被占住，新部位買不進


def case_sparse_years_counted(g):
    """每年只做 50 天也要列入年份比例；天數少的虧損年份不能消失。"""
    m = market(g, dates=pd.bdate_range("2006-01-02", "2025-12-31"))
    years = m.dates.year
    picks = np.concatenate([np.flatnonzero(years == y)[10:60] for y in range(2006, 2025)])
    m.R[:, 0] = m.V[:, 0] = 0.001
    good = g.evaluate(m, frame(m, picks), BASE)
    full = np.flatnonzero((years == 2006) | (years == 2007))[:-1]
    rest = np.concatenate([np.flatnonzero(years == y)[10:60] for y in range(2008, 2025)])
    m.R[:, 0] = m.V[:, 0] = np.where(years <= 2007, 0.01, -0.001)
    bad = g.evaluate(m, frame(m, np.concatenate([full, rest])), BASE)
    return (good["positive_year_share"] == 1.0 and len(good["net_bp_by_year"]) >= 8
            and bad["positive_year_share"] < 0.5)


def case_year_groups(g):
    """每年部位天數 70、20、20、30、5：分成 2006、2007~2010（零頭併入前一組）。"""
    dates = pd.bdate_range("2006-01-02", "2010-12-31")
    active = np.zeros(len(dates), dtype=bool)
    value = np.zeros(len(dates))
    for y, n in zip(range(2006, 2011), (70, 20, 20, 30, 5)):
        rows = np.flatnonzero(dates.year == y)
        active[rows[:n]] = True
        value[rows] = 0.0001 * (y - 2005)
    got = g.year_groups(pd.Series(value, index=dates), active)
    later = value[dates.year >= 2007].mean()
    return list(got) == ["2006", "2007~2010"] and near([got["2006"], got["2007~2010"]], [1.0, round(1e4 * later, 2)])


def case_concentration(g):
    m = market(g)
    m.R[11, 0] = m.V[11, 0] = 0.10
    m.R[12:41, 0] = m.V[12:41, 0] = 0.001
    r = g.evaluate(m, frame(m, range(10, 40)), BASE)
    return r["top_days"] == 1 and r["top_days_share"] > 0.7 and r["net_excl_top_days_bp"] < r["net_bp_per_day"]


def case_recent_halt_not_delisted(g):
    """資料末端前不久才停牌的不算下市；停很久的才認列。"""
    out = []
    for last, expected in ((49, 0.0), (30, 1.0)):
        m = market(g)
        m.traded[last + 1:, 0] = False
        m.last[0] = last
        s = g.simulate(m, target(m, [{0: 1.0}] * (last + 2)), 0, BASE)
        out.append(near(s["delisted_w"], expected))
    return all(out)


def case_long_short_weights(g):
    m = market(g)
    m.R[6] = m.V[6] = 0.01
    sig = pd.concat([frame(m, [5], w=3.0), frame(m, [5], stock=1, w=-1.0)])
    r = g.evaluate(m, sig, BASE)
    # 多空兩列的那天權重合計仍是 1：剔除比例 = 0.25 / 2 天
    two_days = pd.concat([frame(m, [5], w=3.0), frame(m, [5]).assign(stock_id="9999", position=-1.0), frame(m, [6])])
    return r["gross_bp_per_day"] == 25.0 and g.evaluate(m, two_days, BASE)["dropped_share"] == 0.125


def case_dropped_weight(g):
    m = market(g)
    sig = frame(m, range(5, 10))
    other = sig.assign(stock_id="9999")
    return g.evaluate(m, pd.concat([sig, other]), BASE)["dropped_share"] == 0.5


def case_null_is_hedged(g):
    m = market(g, stocks=10)
    m.m[:] = 0.01
    m.R[:] = m.V[:] = 0.01
    m.R[:, 0] = m.V[:, 0] = 0.012
    return g.evaluate(m, frame(m, range(5, 40)), {**BASE, "hedge": True})["null_p"] < 0.05


def case_null_skips_limit_up(g):
    m = market(g, stocks=10)
    m.R[:, 0] = m.V[:, 0] = 0.01
    m.R[:, 1:5] = m.V[:, 1:5] = 0.05
    m.up[:, 1:5] = True
    return g.evaluate(m, frame(m, range(5, 40)), BASE)["null_p"] < 0.05


def case_criteria_change_is_new_trial(g):
    m = market(g)
    sig = frame(m, range(5, 40))
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "t.jsonl"
        return [g.run(m, sig, c, "x", log)["n_trials"] for c in (BASE, {**BASE, "min_days": 10})] == [1, 2]


def case_short_stuck_at_end(g):
    m = market(g, days=10)
    m.up[1:, 0] = True
    return near(g.simulate(m, target(m, [{0: -1.0}]), 0, BASE)["end_w"], 1.0)


def case_each_gate(g):
    good = {"active_days": 5000, "dropped_share": 0.0, "blocked_share": 0.0, "net_bp_per_day": 10.0, "net_t": 2.5,
            "net_p_one_sided": 0.001, "net_delayed_bp_per_day": 5.0, "net_before_split_bp": 8.0,
            "net_after_split_bp": 8.0, "positive_year_share": 0.9, "net_excl_crises_bp": 9.0, "null_p": 0.01}
    bad = [("active_days", 10, "資料足夠"), ("dropped_share", 0.5, "資料足夠"), ("net_t", 1.0, "扣成本後淨報酬"),
           ("net_bp_per_day", -1.0, "扣成本後淨報酬"), ("net_delayed_bp_per_day", -1.0, "延後一日成交"),
           ("net_before_split_bp", -1.0, "分期穩定"), ("net_after_split_bp", -1.0, "分期穩定"),
           ("positive_year_share", 0.1, "分期穩定"), ("net_excl_crises_bp", -1.0, "剔除危機期"),
           ("null_p", 0.5, "負對照（隨機換股）")]
    return all([n for n, ok, _ in g.gates({**good, k: v}, BASE, 1) if not ok] == [gate] for k, v, gate in bad)


def case_data_loading(g):
    """用假的價格檔走一遍 Market 的載入：補值、可疑旗標、漲跌停、停牌、beta 不偷看當日。"""
    dates = pd.bdate_range("2020-01-01", periods=300)
    mkt = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300), index=dates)
    sids = ["1000", "1001"]
    R = pd.DataFrame({s: mkt for s in sids})
    R.iloc[200, 0] = 0.09
    close, spread, vol = (pd.DataFrame(v, index=dates, columns=sids) for v in (100.0, 0.0, 1000.0))

    def day(t, price, change, ret):
        close.iloc[t, 1], spread.iloc[t, 1], R.iloc[t, 1] = price, change, ret

    day(210, 60.0, -40.0, np.nan)   # 參考價報酬 -40%：可疑
    day(212, 115.0, 15.0, np.nan)   # +15%：補值、不可疑
    day(214, 30.0, 0.0, np.nan)     # 漲跌欄 0 的大跌（前一日收盤 100）
    day(216, 85.0, 0.0, -0.02)      # 漲跌欄 0 但研究資料有報酬：用研究資料
    day(220, 110.0, 10.0, 0.10)     # 漲停
    day(222, 90.0, -10.0, -0.10)    # 跌停
    vol.iloc[230, 1] = 0.0          # 沒成交
    vol.iloc[281:, 1] = 0.0         # 之後不再交易
    liq = pd.DataFrame({"year": [2020, 2020], "stock_id": sids, "q": [3, 5]})
    saved = {k: getattr(g, k) for k in ("load_returns", "load_market", "DIR", "ROOT")}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "output").mkdir()
        liq.to_csv(root / "output" / "tw_liquidity_labels.csv", index=False)
        for s in sids:
            pd.DataFrame({"date": dates.astype(str), "close": close[s], "spread": spread[s],
                          "Trading_Volume": vol[s]}).iloc[::-1].to_parquet(root / f"px_{s}.parquet")
        g.load_returns = lambda _: (np.log1p(R), None)
        g.load_market = lambda: np.log1p(mkt)
        g.DIR = g.ROOT = root
        try:
            m = g.Market()
        finally:
            for k, v in saved.items():
                setattr(g, k, v)
    v, sus = m.V[:, 1], m.suspect[:, 1]
    return (near(v[[210, 212, 214, 216]], [-0.4, 0.15, -0.7, -0.02])
            and list(sus[[210, 212, 214, 216]]) == [True, False, True, False] and sus.sum() == 2
            and bool(m.up[220, 1]) and bool(m.down[222, 1]) and m.up.sum() == 1 and m.down.sum() == 1
            and not m.traded[230, 1] and m.price[230, 1] == 100.0 and m.last[1] == 280
            and abs(m.beta[200, 0] - 1) < 1e-9 and abs(m.beta[201, 0] - 1) > 1e-3
            and m.q[0].tolist() == [3, 5])


def case_official_limits(g):
    """除權息日用官方漲跌停價；減資日用參考價判漲跌停並計報酬。"""
    dates = pd.bdate_range("2020-01-01", periods=10)
    close = [100.0, 99.0, 99.0, 99.0, 99.0, 132.0, 132.0, 132.0, 132.0, 132.0]
    spread = [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    R = pd.DataFrame({"1000": np.zeros(10)}, index=dates)
    R.iloc[5, 0] = np.nan
    saved = {k: getattr(g, k) for k in ("load_returns", "load_market", "DIR", "ROOT")}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "output").mkdir()
        pd.DataFrame({"year": [2020], "stock_id": ["1000"], "q": [3]}).to_csv(root / "output" / "tw_liquidity_labels.csv", index=False)
        pd.DataFrame({"date": dates.astype(str), "close": close, "spread": spread,
                      "Trading_Volume": 1000.0}).to_parquet(root / "px_1000.parquet")
        pd.DataFrame({"date": [str(dates[1].date())], "max_price": [99.0], "min_price": [81.0]}).to_parquet(root / "dv_1000.parquet")
        pd.DataFrame({"stock_id": ["1000"], "date": [dates[5]], "prev_close": [99.0], "ref_price": [120.0]}).to_parquet(root / "actions.parquet")
        g.load_returns = lambda _: (R, None)
        g.load_market = lambda: pd.Series(0.0, index=dates)
        g.DIR = g.ROOT = root
        try:
            m = g.Market()
        finally:
            for k, v in saved.items():
                setattr(g, k, v)
    return (bool(m.up[1, 0]) and bool(m.up[5, 0]) and m.up.sum() == 2
            and near(m.V[5, 0], 132 / 120 - 1) and not m.suspect[5, 0])


CASES = {name[5:]: fn for name, fn in globals().items() if name.startswith("case_")}


def run_cases(g) -> dict:
    out = {}
    for name, fn in CASES.items():
        try:
            out[name] = bool(fn(g))
        except Exception:  # noqa: BLE001  弄壞的版本丟例外也算抓到
            out[name] = False
    return out


# （說明, 原文, 改壞後）
MUTATIONS = [
    ("鎖漲停可以買", "((d > 0) & mkt.up[t])", "((d > 0) & mkt.up[t] & False)"),
    ("鎖跌停可以賣", "((d < 0) & mkt.down[t])", "((d < 0) & mkt.down[t] & False)"),
    ("停牌可以交易", "(~mkt.traded[t] & (d != 0))", "(~mkt.traded[t] & (d != 0) & False)"),
    ("訊號結束就停止模擬", "(i < n or held.any() or hedge != 0)", "(i < n + 1)"),
    ("縮放只做一次", "            stuck = again\n", "            stuck = again\n            break\n"),
    ("不縮放", "if frozen + free <= 1 + 1e-12 or free == 0:", "if True:"),
    ("下市不認損失", 'np.where(w > 0, -c["delist_loss"], 0.0)', "0.0"),
    ("可疑報酬照單全收", "r = np.where(suspect & (w * r > 0), 0.0, r)", "r = r"),
    ("避險不扣大盤", "r = r - beta * mkt.m[t + 1]", "r = r"),
    ("停牌日不避險", "r = r - beta * mkt.m[t + 1]", "r = r - np.where(traded, beta * mkt.m[t + 1], 0.0)"),
    ("避險每天收費", 'abs(target_hedge - hedge) * c["hedge_roundtrip"] / 2', 'abs(target_hedge) * c["hedge_roundtrip"]'),
    ("避險不收費", 'abs(target_hedge - hedge) * c["hedge_roundtrip"] / 2', "0.0"),
    ("不收手續費", 'comm = COMMISSION * c["commission_multiplier"]', "comm = 0.0"),
    ("不收證交稅", "sells * (comm + half + TAX)", "sells * (comm + half)"),
    ("不收價差", 'half = np.nan_to_num(c["spread_ticks"]', 'half = 0 * np.nan_to_num(c["spread_ticks"]'),
    ("不收放空手續費", "+ new_short * SHORT_FEE", "+ new_short * 0"),
    ("不收借券費", 'day_cost += np.clip(-new, 0, None).sum() * c["borrow_rate_annual"] / 252', "pass"),
    ("延後關卡沒延後", "np.vstack([np.zeros(len(mkt.sids)), target])", "target"),
    ("危機期沒剔除", "crisis |= (dates >= a) & (dates <= b)", "pass"),
    ("分期切點失效", 'series[dates < c["split_date"]], series[dates >= c["split_date"]]', "series, series"),
    ("正報酬年份寫死", "if years else 0.0", "if years else 0.0\n    pos_share = 1.0"),
    ("多重檢定不校正", 'r["net_p_one_sided"] * n_trials', 'r["net_p_one_sided"]'),
    ("試驗數不累計", "return len(trials)", "return 1"),
    ("負對照不分流動性組", "key = d_i * 6 + mkt.q[nxt][d_i, s_i]", "key = d_i * 6"),
    ("天數含續抱的日子", "active[:n_sig] = (W[:n_sig] * target[:n_sig] != 0).any(axis=1)", "active[:] = np.abs(W).sum(axis=1) > 0"),
    ("天數少的年份丟掉", "            groups[-1] += cur\n", "            pass\n"),
    ("年份不併組", "        if n >= YEAR_DAYS:\n", "        if True:\n"),
    ("集中度算反", "top_sum, total = ranked[-top_n:].sum()", "top_sum, total = ranked[:top_n].sum()"),
    ("漲跌欄 0 的跳動當 0", "self.V = np.where(no_ref, jump, self.V)", "pass"),
    ("漲跌欄 0 的跳動不列可疑", "> SUSPECT_RET)) | no_ref", "> SUSPECT_RET))"),
    ("停牌大跳動不補值", "self.V = np.where(fill, ref_ret, self.R)", "self.V = self.R"),
    ("參考價報酬不列可疑", "(fill & (np.abs(np.nan_to_num(ref_ret)) > SUSPECT_RET))", "(fill & False)"),
    ("beta 偷看當日", "var().to_numpy()[:, None]).shift(1)", "var().to_numpy()[:, None])"),
    ("漲停旗標恆假", "self.up[i, j] = (prev > 0) &", "self.up[i, j] = False &"),
    ("下市判定 0 天", "CEASED_GAP = 20", "CEASED_GAP = 0"),
    ("下市判定 2000 天", "CEASED_GAP = 20", "CEASED_GAP = 2000"),
    ("正規化不取絕對值", "transform(lambda x: x.abs().sum())", "transform(lambda x: abs(x.sum()))"),
    ("剔除權重恆 0", 'round(float((no_data_w + sim["unpriced_w"]) / total_w), 4)', "0.0"),
    ("不檢查剔除權重", 'and r["dropped_share"] <= c["max_dropped_share"]', ""),
    ("不檢查天數", 'r["active_days"] >= c["min_days"] and ', ""),
    ("不檢查 t", ' and r["net_t"] >= c["min_net_t"]', ""),
    ("延後關卡恆過", 'r["net_delayed_bp_per_day"] > 0,', "True,"),
    ("危機關卡恆過", 'r["net_excl_crises_bp"] > 0,', "True,"),
    ("分期關卡恆過", "before is not None and after is not None and before > 0 and after > 0\n         and", "True or"),
    ("負對照關卡恆過", 'r["null_p"] <= c["null_alpha"],', "True,"),
    ("負對照不扣大盤", "pool = pool - mkt.beta[t0 + 1 + d_i, s_i] * mkt.m[t0 + 1 + d_i]", "pass"),
    ("負對照含漲跌停", "& ~mkt.up[span] & ~mkt.down[span]", ""),
    ("負對照 p 恆小", ">= gross.mean()).sum()", ">= np.inf).sum()"),
    ("試驗鍵不含判準", "(canon + json.dumps(c, sort_keys=True))", "canon"),
    ("空方續抱不算", '"end_w": 0.0 if goal.any() else float(np.abs(held).sum()),', '"end_w": 0.0 if goal.any() else float(np.clip(held, 0, None).sum()),'),
    ("空方下市認獲利", 'np.where(w > 0, -c["delist_loss"], 0.0)', '-np.sign(w) * c["delist_loss"]'),
    ("除權息日漲跌停仍用漲跌欄", "if hi > 0 and lo > 0:", "if False:"),
    ("事件日不用參考價", "if row.ref_price > 0:", "if False:"),
    ("可疑一律歸零", "r = np.where(suspect & (w * r > 0), 0.0, r)", "r = np.where(suspect, 0.0, r)"),
]


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("gonogo_mutant")
    mod.__file__ = str(ROOT / "gonogo.py")
    exec(compile(src, "gonogo_mutant", "exec"), mod.__dict__)
    return mod


def mutate() -> list[str]:
    """回傳沒被任何定向案例抓到的改法。找不到原文的改法視為清單過期，也列出。"""
    src = (ROOT / "gonogo.py").read_text(encoding="utf-8")
    missed = []
    for name, old, new in MUTATIONS:
        if old not in src:
            missed.append(f"{name}（原文已不存在）")
            continue
        bad = load(src.replace(old, new))
        if name == "負對照不分流動性組":
            bad = load(src.replace(old, new).replace("pk = day * 6 + mkt.q[t + 1, j]", "pk = day * 6"))
        if all(run_cases(bad).values()):
            missed.append(name)
    return missed


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import gonogo

    res = run_cases(gonogo)
    for k, v in res.items():
        print(("PASS " if v else "FAIL ") + k)
    ok = all(res.values())
    if "--mutate" in sys.argv:
        missed = mutate()
        print(f"故意弄壞 {len(MUTATIONS)} 項，沒抓到：{missed or '無'}")
        ok = ok and not missed
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
