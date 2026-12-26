"""產生 MANIFEST_SHA256.txt：專案內除 .venv、__pycache__ 與清單本身以外的所有檔案。"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "prereg" / "MANIFEST_SHA256.txt"
SKIP = {".venv", "__pycache__"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


files = sorted((p for p in ROOT.rglob("*") if p.is_file() and p != OUT and not SKIP & set(p.relative_to(ROOT).parts)),
               key=lambda p: p.relative_to(ROOT).as_posix())
OUT.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files), encoding="utf-8", newline="\n")
print(f"files={len(files)}")
print(f"manifest_sha256={sha(OUT)}")
