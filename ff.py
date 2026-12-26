"""下載並快取 Ken French 日頻資料（FF3 因子、10 產業投組）。

產業投組由資料庫依規則分類，沒有存活者偏誤，適合當第二版的測試資產。
輸出：data/cache/ff3.parquet、ind10.parquet（單位：小數，已除以 100）
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff3": "F-F_Research_Data_Factors_daily_CSV.zip",
    "ind10": "10_Industry_Portfolios_daily_CSV.zip",
}
CACHE = Path(__file__).parent / "data" / "cache"


def _parse(raw: str) -> pd.DataFrame:
    """取檔案中第一張表（日期為 8 位數字的連續列）。"""
    lines = raw.splitlines()
    header, rows = None, []
    for i, ln in enumerate(lines):
        first = ln.split(",")[0].strip()
        if first.isdigit() and len(first) == 8:
            if header is None:
                header = [c.strip() for c in lines[i - 1].split(",")]
            rows.append(ln)
        elif rows:
            break
    cols = ["Date"] + header[1:]
    df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=cols)
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
    df = df.set_index("Date").replace([-99.99, -999], float("nan"))
    return df / 100.0


def load(name: str) -> pd.DataFrame:
    path = CACHE / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    r = requests.get(BASE + FILES[name], timeout=60, headers={"User-Agent": "research-script"})
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = _parse(z.read(z.namelist()[0]).decode("latin-1"))
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    print(f"[fetch] {name}: {df.shape}, {df.index[0].date()} ~ {df.index[-1].date()}")
    return df


if __name__ == "__main__":
    for n in FILES:
        print(load(n).tail(2))
