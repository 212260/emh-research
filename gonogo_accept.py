"""gonogo.py 的驗收。每個「必須 no-go」的案例都指定該卡在哪一關，避免工具壞掉時照樣通過。

reversal        流動股高波動反轉：卡淨報酬（成本）。
slow_80         持有 10 日的植入訊號（偷看 10 日報酬，方向正確率 80%）：應判 go。
slow_50         同上但純雜訊：卡負對照。
oneday_80       只賺隔日一天的植入訊號：卡「延後一日成交」。
limitup         收盤鎖漲停當天以收盤價買進：買不到，卡淨報酬。
sparse          21 年只交易 21 天：卡資料足夠。
heavy_unknown   少數列數、很大權重落在無資料股票：卡資料足夠。
另外直接測 gates()：每一關單獨不合格時，只有那一關未通過；
並跑 gonogo_unit.py 的定向案例（成交限制、下市、避險、各關卡指標的算法）。
"""
import json
import sys

import numpy as np
import pandas as pd

import gonogo
from fetch_tw import load_returns
from gonogo import OUT, ROOT, Market, gates, report, run
from gonogo_unit import run_cases
from tw_pricelimit import flags
from tw_reversal_robust import build

SEED, N_PICK = 42, 20
HOLD = 10


def reversal_signal(mkt: Market) -> pd.DataFrame:
    """與 tw_cost_model 相同的樣本：Q3~Q5、前日非漲跌停、高波動日，依前日報酬反向。"""
    rets, _ = load_returns(True)
    liq = pd.read_csv(ROOT / "output" / "tw_liquidity_labels.csv", dtype={"stock_id": str})
    d = build(rets, liq, flags(rets.columns, rets.index))
    d = d[(d["H"] == 1) & (d["lag"] != 0)].reset_index()
    signal_day = mkt.dates[mkt.dates.get_indexer(d["date"]) - 1]  # 報酬日的前一個市場交易日
    return pd.DataFrame({"date": signal_day, "stock_id": d["stock_id"], "position": -np.sign(d["lag"])})


def planted_signal(mkt: Market, acc: float, hold: int, years_one_day: bool = False) -> pd.DataFrame:
    """每 hold 天在最流動組挑 20 檔，偷看之後 hold 天的對沖報酬，以機率 acc 給對方向，持有到下次換股。"""
    rng = np.random.default_rng(SEED)
    hedged = mkt.R - mkt.beta * mkt.m[:, None]
    days = range(0, len(mkt.dates) - hold - 1, hold)
    if years_one_day:
        days = [np.flatnonzero(mkt.dates.year == y)[20] for y in range(2006, 2027)]
    rows = []
    for t in days:
        fwd = np.nansum(hedged[t + 1:t + 1 + hold], axis=0)
        cand = np.flatnonzero(np.isfinite(hedged[t + 1]) & (mkt.q[t + 1] == 5) & mkt.traded[t] & ~mkt.up[t] & ~mkt.down[t])
        if len(cand) < N_PICK:
            continue
        pick = rng.choice(cand, N_PICK, replace=False)
        side = np.where(fwd[pick] >= 0, 1.0, -1.0)
        side = np.where(rng.random(N_PICK) < acc, side, -side)
        for k in range(hold):
            rows.append(pd.DataFrame({"date": mkt.dates[t + k], "stock_id": mkt.sids[pick], "position": side}))
    return pd.concat(rows, ignore_index=True)


def limitup_signal(mkt: Market) -> pd.DataFrame:
    t, j = np.nonzero(mkt.up[:-2] & (mkt.q[:-2] == 5))
    return pd.DataFrame({"date": mkt.dates[t], "stock_id": mkt.sids[j], "position": 1.0})


def heavy_unknown(base: pd.DataFrame) -> pd.DataFrame:
    days = base["date"].drop_duplicates().iloc[::10]
    extra = pd.DataFrame({"date": days, "stock_id": "0000", "position": 200.0})
    return pd.concat([base, extra], ignore_index=True)


def gate_checks(c: dict) -> dict:
    good = {"active_days": 5000, "dropped_share": 0.0, "blocked_share": 0.0, "net_bp_per_day": 10.0, "net_t": 5.0,
            "net_p_one_sided": 1e-6, "net_delayed_bp_per_day": 5.0, "net_before_split_bp": 8.0,
            "net_after_split_bp": 8.0, "positive_year_share": 0.9, "net_excl_crises_bp": 9.0, "null_p": 0.01}
    bad = {
        "資料足夠": [{"active_days": c["min_days"] - 1}, {"dropped_share": c["max_dropped_share"] + 0.01}],
        "扣成本後淨報酬": [{"net_bp_per_day": -1.0}, {"net_t": c["min_net_t"] - 0.1}],
        "延後一日成交": [{"net_delayed_bp_per_day": -1.0}],
        "分期穩定": [{"net_before_split_bp": -1.0}, {"net_after_split_bp": -1.0}, {"positive_year_share": 0.5}],
        "剔除危機期": [{"net_excl_crises_bp": -1.0}],
        "負對照（隨機換股）": [{"null_p": 0.5}],
        "多重檢定": [{"net_p_one_sided": 0.04}],
    }
    failed = lambda r: [n for n, ok, _ in gates(r, c, 3) if not ok]
    out = {"gates(): 全部合格時通過": failed(good) == []}
    for name, changes in bad.items():
        out[f"gates(): 只有「{name}」擋下"] = all(failed({**good, **ch}) == [name] for ch in changes)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    c = json.loads((ROOT / "gonogo_criteria.json").read_text(encoding="utf-8"))
    mkt = Market()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "accept_trials.jsonl"  # 驗收用的試驗紀錄，不混入正式紀錄
    log.unlink(missing_ok=True)

    slow = planted_signal(mkt, 0.8, HOLD)
    cases = {
        "reversal": reversal_signal(mkt),
        "slow_80": slow,
        "slow_50": planted_signal(mkt, 0.5, HOLD),
        "oneday_80": planted_signal(mkt, 0.8, 1),
        "limitup": limitup_signal(mkt),
        "sparse": planted_signal(mkt, 1.0, 1, years_one_day=True),
        "heavy_unknown": heavy_unknown(slow),
    }
    results = {}
    for name, sig in cases.items():
        r = run(mkt, sig, c, name, log)
        results[name] = r
        (OUT / f"{name}.md").write_text(report(r), encoding="utf-8")
        print(f"{name}: {r['verdict']} active={r['active_days']} gross/day={r['gross_bp_per_day']} per_pos={r['gross_bp_per_position']} "
              f"cost={r['cost_bp_per_day']} net={r['net_bp_per_day']} delayed={r['net_delayed_bp_per_day']} t={r['net_t']} "
              f"null_p={r['null_p']} dropped={r['dropped_share']} blocked={r['blocked_share']} delist={r['delisted_weight']} "
              f"failed={r['failed_gates']}", flush=True)
    (OUT / "accept.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    def fails(name: str, gate: str) -> bool:
        return gate in results[name]["failed_gates"]

    checks = {
        "reversal 卡淨報酬": fails("reversal", "扣成本後淨報酬"),
        "slow_80 判 go": results["slow_80"]["verdict"] == "go",
        "slow_50 卡負對照": fails("slow_50", "負對照（隨機換股）"),
        "oneday_80 卡延後一日成交": fails("oneday_80", "延後一日成交"),
        "oneday_80 每日全換的成本在 50~75 bp（成本有算進去）": 50 <= results["oneday_80"]["cost_bp_per_day"] <= 75,
        "limitup 卡淨報酬": fails("limitup", "扣成本後淨報酬"),
        "limitup 多數買單未成交": results["limitup"]["blocked_share"] > 0.5,
        "sparse 卡資料足夠": fails("sparse", "資料足夠"),
        "heavy_unknown 卡資料足夠": fails("heavy_unknown", "資料足夠"),
        **gate_checks(c),
        **{f"定向案例 {k}": v for k, v in run_cases(gonogo).items()},
    }
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
