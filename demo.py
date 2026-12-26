"""免抓資料的 go/no-go 範例：用合成的假市場跑兩個策略。

  python demo.py

全部資料都是程式亂數產生的，不是任何真實股票。假市場裡事先植入了兩種規律：
個股有緩慢變動的長期趨勢，以及很弱的隔日反轉。兩個策略都只用當日（含）以前的價格。
結果只示範工具怎麼讀，不代表這類策略在真實市場有效。
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import gonogo
from tw_pricelimit import tick_size

ROOT = Path(__file__).parent
OUT = ROOT / "output" / "demo"
N_STOCKS, TOP = 100, 10
WARMUP = 150  # gonogo 要有 120 天以上的歷史才算得出 beta


def fake_market(seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳 (收盤價, 大盤報酬)。每檔 = 大盤 + 趨勢 - 0.08 × 昨日自身波動 + 雜訊。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", "2019-12-31")
    n = len(dates)
    mkt = rng.normal(0.0003, 0.008, n)
    drift = np.zeros((n, N_STOCKS))
    state = rng.choice([-0.0015, 0.0, 0.0015], N_STOCKS)
    for t in range(n):
        switch = rng.random(N_STOCKS) < 1 / 250  # 平均約一年換一次趨勢
        state = np.where(switch, rng.choice([-0.0015, 0.0, 0.0015], N_STOCKS), state)
        drift[t] = state
    noise = rng.normal(0, 0.018, (n, N_STOCKS))
    idio = noise.copy()
    idio[1:] -= 0.08 * noise[:-1]
    ret = np.clip(mkt[:, None] + drift + idio, -0.095, 0.095)

    price = np.empty((n, N_STOCKS))
    last = np.full(N_STOCKS, 60.0)
    for t in range(n):
        raw = last * (1 + ret[t])
        tick = tick_size(raw)
        last = np.maximum(np.round(raw / tick) * tick, 1.0).round(2)
        price[t] = last
    sids = [f"S{k:03d}" for k in range(N_STOCKS)]  # 刻意不用像真股票的代號
    return pd.DataFrame(price, index=dates, columns=sids), pd.Series(mkt, index=dates)


def load(close: pd.DataFrame, mkt: pd.Series, root: Path) -> gonogo.Market:
    """把假市場寫成 gonogo 讀的檔案格式，再用正式的載入程式讀回來。"""
    prev = close.shift(1).fillna(close)
    for sid in close.columns:
        pd.DataFrame({"date": close.index.astype(str), "close": close[sid],
                      "spread": (close[sid] - prev[sid]).round(2), "Trading_Volume": 1000.0}
                     ).to_parquet(root / f"px_{sid}.parquet")
    (root / "output").mkdir()
    pd.DataFrame([(y, s, 1 + k % 5) for y in sorted(set(close.index.year)) for k, s in enumerate(close.columns)],
                 columns=["year", "stock_id", "q"]).to_csv(root / "output" / "tw_liquidity_labels.csv", index=False)
    logret = np.log(close / prev)
    gonogo.load_returns = lambda _: (logret, None)
    gonogo.load_market = lambda: np.log1p(mkt)
    gonogo.DIR = gonogo.ROOT = root
    return gonogo.Market()


def pick(score: pd.DataFrame, every: int) -> pd.DataFrame:
    """每個交易日持有分數最高的 TOP 檔，名單每 every 天換一次。"""
    rows = []
    names: list[str] = []
    for i, (date, s) in enumerate(score.iloc[WARMUP:-1].iterrows()):
        if s.isna().all():
            continue
        if not names or i % every == 0:
            names = list(s.nlargest(TOP).index)
        rows += [(date.date().isoformat(), sid, 1.0) for sid in names]
    return pd.DataFrame(rows, columns=["date", "stock_id", "position"])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    criteria = json.loads((ROOT / "gonogo_criteria.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    print("產生假市場資料中（全部是亂數，不是真實股票）……")
    close, mkt = fake_market()
    strategies = {
        "短線抄底": ("每天買昨天跌最多的 10 檔", pick(-close.pct_change(fill_method=None), 1)),
        "長期動能": ("買過去 120 天漲最多的 10 檔，每 60 天換股", pick(close.pct_change(120, fill_method=None), 60)),
    }
    with tempfile.TemporaryDirectory() as d:
        market = load(close, mkt, Path(d))
        log = Path(d) / "trials.jsonl"  # 範例的試驗次數不寫進正式紀錄
        for name, (desc, signal) in strategies.items():
            signal.to_csv(OUT / f"{name}.csv", index=False)
            r = gonogo.run(market, signal, criteria, name, log)
            (OUT / f"{name}.md").write_text(gonogo.report(r), encoding="utf-8")
            print(f"\n【{name}】{desc}")
            print(f"  結果：{r['verdict'].upper()}"
                  + ("（只代表可以進入人工審查）" if r["verdict"] == "go" else f"，卡在：{'、'.join(r['failed_gates'])}"))
            print(f"  平均每天：扣成本前 {r['gross_bp_per_day']} bp，成本 {r['cost_bp_per_day']} bp，"
                  f"扣成本後 {r['net_bp_per_day']} bp（1 bp = 0.01%，已扣掉大盤漲跌）")
    print(f"\n訊號檔與完整報告在 {OUT}")
    print("訊號檔就是你自己策略要準備的格式：date, stock_id, position。")


if __name__ == "__main__":
    main()
