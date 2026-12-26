import pathlib
import json, sys, datetime, pathlib, requests
out = pathlib.Path(str(pathlib.Path(__file__).resolve().parents[2]) + '/data/tw/ref_20261226')
out.mkdir(exist_ok=False)
F = "https://api.finmindtrade.com/api/v4/data"
src = {
 "twse_listed": ("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", None),
 "tpex_listed": ("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", None),
 "capital_reduction": (F, {"dataset":"TaiwanStockCapitalReductionReferencePrice","start_date":"2004-01-01"}),
 "split": (F, {"dataset":"TaiwanStockSplitPrice","start_date":"2004-01-01"}),
 "par_value": (F, {"dataset":"TaiwanStockParValueChange","start_date":"2004-01-01"}),
}
for n,(u,p) in src.items():
    try:
        r = requests.get(u, params=p, timeout=120); j = r.json()
        rows = j["data"] if isinstance(j, dict) else j
        (out/f"{n}.json").write_bytes(r.content)
        print(n, r.status_code, len(rows), len(r.content), None if not rows else rows[-1])
    except Exception as e:
        print(n, "FAIL", type(e).__name__, str(e)[:200])
