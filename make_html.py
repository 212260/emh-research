"""把 SUMMARY.md 轉成單檔 HTML（內嵌樣式，無外部資源，可直接用瀏覽器開）。"""
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).parent
md = (ROOT / "SUMMARY.md").read_text(encoding="utf-8")
# 單檔分享：連到其他 md 的連結改為純文字（對方不一定有那些檔案）
md = re.sub(r"\[([^\]]+)\]\((?:README|SUMMARY_detail)\.md\)", r"\1", md)
body = markdown.markdown(md, extensions=["tables", "fenced_code"])
css = """
:root{--fg:#1b1f24;--muted:#57606a;--line:#d0d7de;--bg:#fff;--soft:#f6f8fa;--accent:#1f4e79}
@media(prefers-color-scheme:dark){:root{--fg:#e6edf3;--muted:#9da7b3;--line:#30363d;--bg:#0d1117;--soft:#161b22;--accent:#79b8ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.7 -apple-system,"Segoe UI","Noto Sans TC","Microsoft JhengHei",sans-serif}
main{max-width:920px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:1.7rem;border-bottom:2px solid var(--accent);padding-bottom:.4em}
h2{font-size:1.25rem;margin-top:2.2em;padding-bottom:.25em;border-bottom:1px solid var(--line);color:var(--accent)}
table{border-collapse:collapse;width:100%;margin:1em 0;font-size:.92rem;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{background:var(--soft)}
code{background:var(--soft);padding:.1em .35em;border-radius:4px;font-size:.9em}
pre{background:var(--soft);padding:12px 14px;border-radius:6px;overflow-x:auto}
pre code{background:none;padding:0}
blockquote{margin:1em 0;padding:.2em 1em;border-left:4px solid var(--accent);color:var(--muted)}
li{margin:.25em 0}
@media print{main{max-width:none}a{color:inherit}}
"""
html = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>最終版總結報告：用 CAPM／EMH 找市場無效率時段</title>
<style>{css}</style></head><body><main>
{body}
</main></body></html>
"""
out = ROOT / "SUMMARY.html"
out.write_text(html, encoding="utf-8")
print(out, len(html))
