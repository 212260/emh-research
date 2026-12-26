"""R11：樣本外資料快照。抓到新目錄，已存在的檔案永不覆蓋（中斷後重跑會續抓），完成後寫 SNAPSHOT.json 封存。

用法（2030-01-01 之後才會執行）：
  python oos_fetch.py data/oos_snapshot_YYYYMMDD
之後：
  python oos_fetch.py data/oos_snapshot_YYYYMMDD --s3       # 寫出 liquidity_labels.csv、s3a.csv、s3b.csv
  python gonogo.py <快照>/s3a.csv prereg/gonogo_criteria_oos.json --data-dir <快照>
"""
import collections
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

import fetch_tw
import oos_rules

START, END = "2004-02-11", "2029-12-31"
FINMIND = "https://api.finmindtrade.com/api/v4/data"
NOT_BEFORE = dt.date(2030, 1, 1)
NO_TRUNCATE = pd.Timestamp("1900-01-01")


def get_json(url: str, params: dict) -> object:
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=120)
            return json.loads(r.content.decode("utf-8-sig"))
        except (requests.RequestException, ValueError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"抓取失敗：{url} {params}")


def finmind(dataset: str, **kw) -> pd.DataFrame:
    while True:
        try:
            return fetch_tw.api(dataset, **kw)
        except fetch_tw.RateLimit:
            print("FinMind 額度用完，10 分鐘後續抓", flush=True)
            time.sleep(600)


def roc(s) -> pd.Timestamp:
    s = str(s).strip().replace("/", "").replace("-", "").replace(".", "")
    if len(s) < 6 or not s.isdigit():
        return pd.NaT
    return pd.Timestamp(year=int(s[:-4]) + 1911, month=int(s[-4:-2]), day=int(s[-2:]))


def number(x) -> float:
    s = str(x).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def build_actions(raw: dict) -> pd.DataFrame:
    """R5：減資（證交所、櫃買中心）＋分割與面額變更（FinMind）。"""
    tp = raw["tpex_reduction"]["tables"][0]
    if len(tp["data"]) != tp["totalCount"]:
        raise ValueError("櫃買中心減資資料不完整")
    rows = []
    for source, data in (("twse_reduction", raw["twse_reduction"]["data"]), ("tpex_reduction", tp["data"])):
        rows += [(r[1].strip(), roc(r[0]), number(r[3]), number(r[4]), source) for r in data]
    rows += [(r["stock_id"], pd.Timestamp(r["date"]), r["before_price"], r["after_price"], "split") for r in raw["split"]["data"]]
    rows += [(r["stock_id"], pd.Timestamp(r["date"]), r["before_close"], r["after_ref_close"], "par_value")
             for r in raw["par_value"]["data"]]
    t = pd.DataFrame(rows, columns=["stock_id", "date", "prev_close", "ref_price", "source"])
    return t.drop_duplicates(["stock_id", "date"])


def build_listing(raw: dict, stock_ids) -> pd.DataFrame:
    """R3（v1.1）：最早進入上市或上櫃的日期；查不到、或轉上市但查不到上櫃日期者不剔除。"""
    events, note = collections.defaultdict(list), {}
    tw = raw["twse_newlisting"]
    f = tw["fields"]
    for r in tw["data"]:
        s, d = str(r[f.index("公司代號")]).strip(), roc(r[f.index("股票上市買賣日期")])
        if pd.notna(d):
            events[s].append((d, "twse"))
            note[s] = str(r[f.index("備註")])
    for name, data in raw.items():
        if name.startswith("tpex_latest_"):
            for r in data["tables"][0]["data"]:
                if pd.notna(roc(r[3])):
                    events[str(r[1]).strip()].append((roc(r[3]), "tpex"))
    for name, code, date, market in (("twse_listed", "公司代號", "上市日期", "twse"),
                                     ("tpex_listed", "SecuritiesCompanyCode", "DateOfListing", "tpex")):
        for r in raw[name]:
            d = pd.to_datetime(str(r[date]).strip(), format="%Y%m%d", errors="coerce")
            if pd.notna(d):
                events[str(r[code]).strip()].append((d, market))
    rows = []
    for s in stock_ids:
        ev = events.get(s, [])
        if not ev:
            rows.append((s, NO_TRUNCATE, "no_record_pre_coverage"))
        elif "櫃" in note.get(s, "") and not any(m == "tpex" for _, m in ev):
            rows.append((s, NO_TRUNCATE, "transfer_from_pre2005_otc"))
        else:
            rows.append((s, min(ev)[0], "record"))
    return pd.DataFrame(rows, columns=["stock_id", "list_date", "basis"])


def reference_requests(end: str) -> dict:
    """名稱 -> (網址, 參數)。"""
    ymd, slash, years = end.replace("-", ""), end.replace("-", "/"), range(2005, int(end[:4]) + 1)
    out = {
        "twse_listed": ("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", {}),
        "tpex_listed": ("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", {}),
        "twse_newlisting": ("https://www.twse.com.tw/rwd/zh/company/newlisting", {"yy": "all", "response": "json"}),
        "twse_reduction": ("https://www.twse.com.tw/rwd/zh/reducation/TWTAUU",
                           {"startDate": "20110101", "endDate": ymd, "response": "json"}),
        "tpex_reduction": ("https://www.tpex.org.tw/www/zh-tw/bulletin/revivt",
                           {"startDate": "2011/01/01", "endDate": slash, "response": "json"}),
        "split": (FINMIND, {"dataset": "TaiwanStockSplitPrice", "start_date": "2004-01-01", "end_date": end}),
        "par_value": (FINMIND, {"dataset": "TaiwanStockParValueChange", "start_date": "2004-01-01", "end_date": end}),
    }
    for y in years:
        out[f"tpex_latest_{y}"] = ("https://www.tpex.org.tw/www/zh-tw/company/latest",
                                   {"date": str(y), "code": "", "select": "all", "response": "json"})
    return out


def check_reference(name: str, params: dict, data) -> None:
    """回應不是預期內容就停下，不存檔。"""
    ok = bool(data)
    if isinstance(data, dict):
        if name.startswith("tpex_latest_"):
            t = data.get("tables", [{}])[0]
            ok = str(data.get("date")) == params["date"] and len(t.get("data", [])) == t.get("totalCount")
        elif name == "tpex_reduction":
            ok = "tables" in data
        else:
            ok = "data" in data
    if not ok:
        raise RuntimeError(f"{name} 回應異常，未存檔：{str(data)[:200]}")


def fetch(out: Path, end: str = END, today: dt.date | None = None) -> None:
    if (today or dt.date.today()) < NOT_BEFORE:
        raise SystemExit(f"依預先登記，{NOT_BEFORE} 前不抓樣本外資料")
    if (out / "SNAPSHOT.json").exists():
        raise SystemExit(f"{out} 已封存，要重抓請用新目錄")
    (out / "ref").mkdir(parents=True, exist_ok=True)
    fetch_tw.DIR = out  # build_universe／cached 都寫進快照目錄
    raw = {}
    for name, (url, params) in reference_requests(end).items():
        p = out / "ref" / f"{name}.json"
        if not p.exists():
            data = get_json(url, params)
            check_reference(name, params, data)
            p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            time.sleep(1.5)
        raw[name] = json.loads(p.read_text(encoding="utf-8"))
    ids = [s for s in fetch_tw.build_universe(True)["stock_id"] if oos_rules.in_universe(s)]
    fetch_tw.cached("taiex_tr", lambda: finmind("TaiwanStockTotalReturnIndex", data_id="TAIEX",
                                                start_date="2003-01-01", end_date=end))
    for i, sid in enumerate(ids):
        fetch_tw.cached(f"px_{sid}", lambda: finmind("TaiwanStockPrice", data_id=sid, start_date=START, end_date=end))
        fetch_tw.cached(f"dv_{sid}", lambda: finmind("TaiwanStockDividendResult", data_id=sid, start_date=START, end_date=end))
        if i % 100 == 0:
            print(f"{i}/{len(ids)}", flush=True)
    for name, table in (("actions", build_actions(raw)), ("listing_merged", build_listing(raw, ids))):
        table.to_parquet(out / f"{name}.parquet")
    hashes = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "SNAPSHOT.json").write_text(
        json.dumps({"fetched": dt.datetime.now().isoformat(), "end": end, "sha256": hashes}, indent=1), encoding="utf-8")
    print(f"完成：{len(ids)} 檔")


def load(snapshot: Path):
    """讀快照，回傳 (frames, calendar)。"""
    uni = pd.read_csv(snapshot / "universe_full.csv", dtype={"stock_id": str})
    listing = pd.read_parquet(snapshot / "listing_merged.parquet")
    actions = pd.read_parquet(snapshot / "actions.parquet")
    frames, calendar, _ = oos_rules.load_frames(snapshot, uni["stock_id"], listing, actions)
    return frames, calendar


def write_s3(snapshot: Path, start=oos_rules.OOS_START, end=oos_rules.OOS_END) -> None:
    frames, calendar = load(snapshot)
    oos_rules.liquidity_quintiles(frames).to_csv(snapshot / "liquidity_labels.csv", index=False)
    for name, signal in oos_rules.s3_signals(frames, calendar, start, end).items():
        signal.to_csv(snapshot / f"{name}.csv", index=False)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    if "--s3" in sys.argv:
        write_s3(target)
    else:
        fetch(target)
