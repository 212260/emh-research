"""H1 執行入口：驗快照雜湊 -> load -> build_sample -> evaluate（加 S1、S2 描述），結果只寫一次。

用法（2030-01-01 之後，快照由 oos_fetch.py 抓完封存）：
  python oos_run.py data/oos_snapshot_YYYYMMDD
結果寫到 <快照>/H1_result.json；檔案已存在就拒絕重算。
不改任何資料規則、估計方法或判準；空價格檔只列出，不因此中止。
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

import oos_fetch
import oos_rules

RESULT = "H1_result.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(snapshot: Path) -> list[str]:
    """快照要已封存、雜湊全符、用到的檔案都在清單內。回傳股票池代號。"""
    seal = snapshot / "SNAPSHOT.json"
    if not seal.exists():
        raise SystemExit(f"{snapshot} 沒有 SNAPSHOT.json（未封存），中止")
    meta = json.loads(seal.read_text(encoding="utf-8"))
    hashes = meta["sha256"]
    bad = [n for n, h in hashes.items() if not (snapshot / n).is_file() or sha(snapshot / n) != h]
    if bad:
        raise SystemExit(f"快照有 {len(bad)} 個檔案缺少或雜湊不符，例如 {bad[:5]}，中止")
    need = ["universe_full.csv", "listing_merged.parquet", "actions.parquet"]
    unlisted = [n for n in need if n not in hashes]
    if not unlisted:
        uni = pd.read_csv(snapshot / "universe_full.csv", dtype={"stock_id": str})
        ids = sorted(s for s in uni["stock_id"] if oos_rules.in_universe(s))
        unlisted = [f"{k}_{s}.parquet" for s in ids for k in ("px", "dv") if f"{k}_{s}.parquet" not in hashes]
    if unlisted:
        raise SystemExit(f"有 {len(unlisted)} 個必要檔案不在封存清單內，例如 {unlisted[:5]}，中止")
    return ids


def secondary(sample: pd.DataFrame, start, end) -> dict:
    """S1／S2（原始口徑，不去均值；只描述，不得用來宣稱成功）。

    r = a + b1·lag + b2·H + b3·H×lag，日期分群標準誤。S1 = b3；S2 = b1 + b3（高波動總斜率）。
    """
    df = sample[(sample["date"] >= pd.Timestamp(start)) & (sample["date"] <= pd.Timestamp(end))]
    X = sm.add_constant(df[["lag", "H"]].assign(HL=df["H"] * df["lag"]))
    res = sm.OLS(df["r"], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["date"])[0]})
    high = res.t_test([0, 1, 0, 1])
    return {
        "S1_interaction": float(res.params["HL"]), "S1_t": float(res.tvalues["HL"]),
        "S2_high_vol_slope": float(res.params["lag"] + res.params["HL"]), "S2_t": float(high.tvalue.squeeze()),
        "low_vol_slope": float(res.params["lag"]),
    }


def run(snapshot: Path, start=oos_rules.OOS_START, end=oos_rules.OOS_END, n_sim: int = oos_rules.N_SIM) -> dict:
    """start／end／n_sim 只供測試；命令列一律用登記值。"""
    out = snapshot / RESULT
    if out.exists():
        raise SystemExit(f"{out} 已存在。依登記只看一次，不重算")
    ids = verify(snapshot)
    empty = [s for s in ids if pd.read_parquet(snapshot / f"px_{s}.parquet").empty]
    print(f"股票池 {len(ids)} 檔，空價格檔 {len(empty)} 檔：{' '.join(empty) or '無'}", flush=True)
    frames, calendar = oos_fetch.load(snapshot)
    sample = oos_rules.build_sample(frames, calendar)
    result = {
        "H1": oos_rules.evaluate(sample, calendar, start=start, end=end, n_sim=n_sim),  # 期間未完整會在此中止
        "secondary": secondary(sample, start, end),
        "start": str(pd.Timestamp(start).date()), "end": str(pd.Timestamp(end).date()), "n_sim": n_sim,
        "universe": len(ids), "empty_price_files": empty,
        "snapshot_sha256": sha(snapshot / "SNAPSHOT.json"),
        "code_sha256": {n: sha(Path(__file__).parent / n)
                        for n in ("oos_run.py", "oos_rules.py", "oos_fetch.py", "tw_stocks.py", "tw_pricelimit.py", "fetch_tw.py")},
    }
    text = json.dumps(result, ensure_ascii=False, indent=1)
    with out.open("x", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("用法：python oos_run.py <快照目錄>")
    run(Path(sys.argv[1]))
