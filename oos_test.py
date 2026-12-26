"""oos_rules.py 的手造案例測試；加 --real 另用 2026 年以前的本機資料試跑（draft，缺 R3、R5 輸入）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import oos_rules as o

CAL = pd.bdate_range("2020-01-01", periods=8)
NODV = pd.DataFrame(columns=["date", "before_price", "after_price", "max_price", "min_price"])


def px(rows):
    """rows: (日曆位置, close, spread[, volume])"""
    return pd.DataFrame([{"date": CAL[i], "close": c, "spread": s, "Trading_Volume": (v[0] if v else 1000), "Trading_money": 1e6}
                         for i, c, s, *v in rows])


def test_rules():
    assert [o.in_universe(s) for s in ["2330", "0050", "9105", "23301", "1101"]] == [True, False, False, False, True]
    # 鎖漲停、零成交量不算價格、掛牌日前剔除
    f = o.stock_frame(px([(0, 100, 0), (1, 110, 10), (2, 111, 1, 0), (3, 100, -10)]), NODV, CAL)
    assert list(f.index) == [CAL[0], CAL[1], CAL[3]] and list(f["limit"])[1]
    assert o.stock_frame(px([(0, 100, 0), (1, 101, 1), (2, 102, 1)]), NODV, CAL, list_date=CAL[1]).index[0] == CAL[1]
    # 除權息：還原報酬，漲跌停用官方價
    dv = pd.DataFrame([{"date": CAL[1], "before_price": 100.0, "after_price": 90.0, "max_price": 99.0, "min_price": 81.0}])
    f = o.stock_frame(px([(0, 100, 0), (1, 99, 9)]), dv, CAL)
    assert np.isclose(f["r"].iloc[1], np.log(99 / 90)) and f["limit"].iloc[1]
    # 停牌後跳價：查不到參考價設缺值；查得到就用參考價
    gap = px([(0, 100, 0), (3, 115, 0)])
    assert np.isnan(o.stock_frame(gap, NODV, CAL)["r"].iloc[1])
    act = pd.DataFrame([{"date": CAL[3], "prev_close": 100.0, "ref_price": 120.0}])
    assert np.isclose(o.stock_frame(gap, NODV, CAL, actions=act)["r"].iloc[1], np.log(115 / 120))
    # 連續交易日的大跳動只受 R6（25%）限制
    f = o.stock_frame(px([(0, 100, 0), (1, 120, 0), (2, 160, 0)]), NODV, CAL)
    assert not np.isnan(f["r"].iloc[1]) and np.isnan(f["r"].iloc[2])
    try:
        o.load_frames(Path("."), [], None, None)
        raise AssertionError("缺 R3/R5 輸入應拒絕")
    except ValueError:
        pass
    empty = pd.DataFrame(columns=["stock_id", "list_date", "date", "prev_close", "ref_price"])
    try:
        o.load_frames(Path("no_such_dir"), ["1101"], empty, empty)
        raise AssertionError("缺價格檔應中止")
    except ValueError as e:
        assert "快照缺 2 個檔案" in str(e)


def test_estimator():
    rng = np.random.default_rng(1)
    cal = pd.bdate_range("2020-01-01", periods=121)
    df = pd.DataFrame([(d, s) for d in cal[1:] for s in range(12)], columns=["date", "stock_id"])
    df["H"] = rng.integers(0, 2, len(df)).astype(float)
    df["lag"] = rng.normal(0, 0.02, len(df))
    df["r"] = -0.2 * df["lag"] + rng.normal(0, 0.02, len(df))
    out = o.evaluate(df, cal, start=cal[0], end=cal[-1], n_sim=200)
    m = o._demeaned(df)
    res = sm.OLS(m["r"], m[["lag", "H", "HL"]]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["date"])[0]})
    assert np.isclose(out["theta"], res.params["lag"] + res.params["HL"])
    assert np.isclose(out["t_cluster"], float(np.squeeze(res.t_test([1, 0, 1]).tvalue)))
    assert out["replicated"] and out["p_null"] == 1 / 201
    # 負對照的向量化算法要和「翻號後重算整張表」一致
    s = pd.Series(rng.choice([-1.0, 1.0], len(cal)), index=cal)
    prev = pd.Series(s.shift(1).to_numpy(), index=cal)
    flipped = df.assign(r=df["r"] * df["date"].map(s), lag=df["lag"] * df["date"].map(prev))
    a = o.evaluate(flipped, cal, start=cal[0], end=cal[-1], n_sim=1)["t_cluster"]
    X, y = m[["lag", "H", "HL"]].to_numpy(), m["r"].to_numpy()
    first = np.arange(0, len(df), 12)
    d = np.ones((120, 3))
    d[:, 0] = d[:, 2] = prev.to_numpy()[1:]
    xx = np.add.reduceat(X[:, :, None] * X[:, None, :], first, axis=0) * d[:, :, None] * d[:, None, :]
    xy = np.add.reduceat(X * y[:, None], first, axis=0) * d * s.to_numpy()[1:][:, None]
    assert np.isclose(a, o._theta_t(xx, xy, len(df))[1])
    # 樣本外資料未完整時拒絕
    try:
        o.evaluate(df, cal)
        raise AssertionError("應拒絕期中計算")
    except ValueError:
        pass


def test_s3():
    cal = pd.bdate_range("2015-01-01", periods=900)
    rng = np.random.default_rng(3)
    frames = {}
    for k in range(10):
        r = pd.Series(rng.normal(0, 0.01 * (1 + (np.arange(900) > 700)), 900), index=cal)
        frames[f"{1100 + k}"] = pd.DataFrame({"r": r, "limit": False, "money": 1e6 * (k + 1)})
    sample = o.build_sample(frames, cal)
    sig = o.s3_signals(frames, cal, start=cal[0], end=cal[-1])
    held = sig["s3a"].assign(date=cal[cal.get_indexer(sig["s3a"]["date"]) + 1])
    want = sample[sample["H"] == 1]
    assert len(want) and set(zip(want["date"], want["stock_id"])) == set(zip(held["date"], held["stock_id"]))
    assert np.allclose(held.sort_values(["date", "stock_id"])["position"], -np.sign(want["lag"]))
    # 不偷看未來：改掉某日之後的資料，該日以前的訊號不變
    cut = cal[800]
    later = {s: f.assign(r=f["r"].where(f.index <= cut, 0.05)) for s, f in frames.items()}
    a, b = sig["s3b"], o.s3_signals(later, cal, start=cal[0], end=cal[-1])["s3b"]
    pd.testing.assert_frame_equal(a[a["date"] <= cut].reset_index(drop=True), b[b["date"] <= cut].reset_index(drop=True))


def test_fetch():
    """用假的回應走完整個抓取流程（不連網）。"""
    import datetime as dt
    import json
    import tempfile

    import fetch_tw
    import oos_fetch as f

    def fake_json(url, params):
        if "latest" in url:
            return {"date": params["date"], "tables": [{"totalCount": 0, "data": []}]}
        if "revivt" in url:
            return {"tables": [{"totalCount": 0, "data": []}]}
        if "newlisting" in url:
            return {"fields": ["公司代號", "股票上市買賣日期", "備註"], "data": [["1101", "104.01.05", ""], ["1102", "104.01.05", "櫃轉市"]]}
        if "openapi" in url:
            return [{"公司代號": "1103", "上市日期": "20200102", "SecuritiesCompanyCode": "1104", "DateOfListing": "20200103"}]
        if "TWTAUU" in url:
            return {"data": [["110/01/04", "1101", "x", "1,000.00", "20.00"]]}
        return {"data": []}

    def fake_api(dataset, **kw):
        if dataset == "TaiwanStockInfo":
            return pd.DataFrame({"stock_id": ["1101", "1102", "1103"], "stock_name": "x", "type": "twse"})
        if dataset == "TaiwanStockDelisting":
            return pd.DataFrame({"date": ["2028-01-01"], "stock_id": ["1199"], "stock_name": "x"})
        if dataset == "TaiwanStockPrice":
            return pd.DataFrame({"date": ["2029-01-02", "2029-01-03"], "close": [10.0, 10.1], "spread": [0.0, 0.1],
                                 "Trading_Volume": 1000, "Trading_money": 1e4})
        return pd.DataFrame()

    saved = (f.get_json, fetch_tw.api, fetch_tw.DIR, f.time.sleep)
    f.get_json, fetch_tw.api, f.time.sleep = fake_json, fake_api, lambda s: None
    try:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "snap"
            for bad in (dict(today=dt.date(2029, 12, 31)),):
                try:
                    f.fetch(out, **bad)
                    raise AssertionError("2030 前應拒絕")
                except SystemExit:
                    pass
            assert not out.exists()
            f.fetch(out, today=dt.date(2030, 1, 2))
            meta = json.loads((out / "SNAPSHOT.json").read_text(encoding="utf-8"))
            assert "px_1199.parquet" in meta["sha256"] and "ref/twse_reduction.json" in meta["sha256"]
            listing = pd.read_parquet(out / "listing_merged.parquet").set_index("stock_id")["basis"].to_dict()
            assert listing == {"1101": "record", "1102": "transfer_from_pre2005_otc", "1103": "record", "1199": "no_record_pre_coverage"}
            assert pd.read_parquet(out / "actions.parquet")["prev_close"].tolist() == [1000.0]
            frames, cal = f.load(out)
            assert len(frames) == 4 and len(cal) == 2
            try:
                f.fetch(out, today=dt.date(2030, 1, 2))
                raise AssertionError("封存後應拒絕")
            except SystemExit:
                pass
    finally:
        f.get_json, fetch_tw.api, fetch_tw.DIR, f.time.sleep = saved


def test_tables_match():
    """用本機已下載的原始回應重建 actions／listing，要和既有資料表相同。"""
    import json

    import oos_fetch as f

    ref = Path(__file__).parent / "data/tw/ref_20261226"
    if not ref.exists():
        return
    raw = {p.stem: json.loads(p.read_text(encoding="utf-8-sig"))
           for p in list(ref.glob("*.json")) + list((ref / "listing_history").glob("*.json"))}
    raw.update({"twse_listed": raw["twse_listed"], "tpex_listed": raw["tpex_listed"]})
    a, old = f.build_actions(raw), pd.read_parquet(ref / "actions.parquet")
    pd.testing.assert_frame_equal(a.reset_index(drop=True), old.reset_index(drop=True))
    old = pd.read_parquet(ref / "listing_merged.parquet")
    new = f.build_listing(raw, old["stock_id"])
    assert (new["list_date"].to_numpy() == old["list_date"].to_numpy()).all() and (new["basis"] == old["basis"]).all()


def real():
    root = Path(__file__).parent / "data/tw"
    ids = pd.read_csv(root / "universe_full.csv", dtype={"stock_id": str})["stock_id"]
    ref = root / "ref_20261226"
    actions = pd.read_parquet(ref / "actions.parquet")
    listing = pd.read_parquet(ref / "listing_merged.parquet")  # 最早進入上市或上櫃的日期；早於資料涵蓋者為 1900-01-01
    for name, lst in [("只套用 R5", None), ("R5 + R3（合併掛牌日）", listing)]:
        frames, cal, dropped = o.load_frames(root, ids, lst, actions, draft=True)
        assert cal.max() < o.OOS_START
        sample = o.build_sample(frames, cal)
        print(f"{name}: stocks={len(frames)} 查無掛牌日={len(dropped)} rows={len(sample)}")
        print(o.evaluate(sample, cal, start=sample["date"].min(), end=cal.max()))


if __name__ == "__main__":
    test_rules()
    test_estimator()
    test_s3()
    test_fetch()
    test_tables_match()
    print("tests OK")
    if "--real" in sys.argv:
        real()
