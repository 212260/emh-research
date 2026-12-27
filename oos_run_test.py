"""oos_run.py 的測試：用暫存目錄裡的假快照，不連網、不碰 data/。"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import oos_fetch
import oos_rules
import oos_run

CAL = pd.bdate_range("2015-01-01", periods=900)
ARGS = dict(start=CAL[0], end=CAL[-1], n_sim=20)
EMPTY = "1199"


def seal(d: Path) -> None:
    hashes = {p.name: oos_run.sha(p) for p in d.iterdir() if p.name != "SNAPSHOT.json"}
    (d / "SNAPSHOT.json").write_text(json.dumps({"sha256": hashes}), encoding="utf-8")


def make(d: Path) -> None:
    rng = np.random.default_rng(3)
    ids = [str(1100 + k) for k in range(10)] + [EMPTY]
    pd.DataFrame({"stock_id": ids}).to_csv(d / "universe_full.csv", index=False)
    pd.DataFrame({"stock_id": ids, "list_date": pd.Timestamp("1900-01-01")}).to_parquet(d / "listing_merged.parquet")
    pd.DataFrame(columns=["stock_id", "date", "prev_close", "ref_price"]).to_parquet(d / "actions.parquet")
    for k, s in enumerate(ids):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01 * (1 + (np.arange(900) > 700)), 900)))
        px = pd.DataFrame({"date": CAL.strftime("%Y-%m-%d"), "close": close, "spread": np.diff(close, prepend=close[0]),
                           "Trading_Volume": 1000, "Trading_money": 1e6 * (k + 1)})
        (pd.DataFrame() if s == EMPTY else px).to_parquet(d / f"px_{s}.parquet")
        pd.DataFrame().to_parquet(d / f"dv_{s}.parquet")


def refused(d: Path, expect: str, **kw) -> None:
    try:
        oos_run.run(d, **(kw or ARGS))
    except (SystemExit, ValueError) as e:
        assert expect in str(e), str(e)
        return
    raise AssertionError(f"應中止：{expect}")


def test_run():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        make(d)
        refused(d, "未封存")
        seal(d)
        # 雜湊不符、缺檔、必要檔案不在清單
        p = d / "px_1100.parquet"
        good = p.read_bytes()
        p.write_bytes(good + b"x")
        refused(d, "雜湊不符")
        p.unlink()
        refused(d, "雜湊不符")
        seal(d)
        refused(d, "不在封存清單")
        p.write_bytes(good)
        seal(d)
        # 樣本外期間未完整：不計算也不留結果檔
        refused(d, "樣本外資料未完整", start=oos_rules.OOS_START, end=oos_rules.OOS_END, n_sim=20)
        assert not (d / oos_run.RESULT).exists()
        got = oos_run.run(d, **ARGS)
        frames, cal = oos_fetch.load(d)
        assert got["H1"] == oos_rules.evaluate(oos_rules.build_sample(frames, cal), cal, **ARGS)
        # S1／S2：完整交互模型的斜率等於高、低波動兩組分開迴歸的斜率
        s = oos_rules.build_sample(frames, cal)
        low, high = (np.polyfit(g["lag"], g["r"], 1)[0] for _, g in s.groupby("H"))
        sec = got["secondary"]
        assert np.allclose([sec["low_vol_slope"], sec["S2_high_vol_slope"], sec["S1_interaction"]], [low, high, high - low])
        assert got["empty_price_files"] == [EMPTY] and got["universe"] == 11
        before = (d / oos_run.RESULT).read_bytes()
        refused(d, "只看一次")
        assert (d / oos_run.RESULT).read_bytes() == before


if __name__ == "__main__":
    test_run()
    print("tests OK")
