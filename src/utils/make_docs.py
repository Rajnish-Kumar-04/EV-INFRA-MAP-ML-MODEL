"""
Build docs/methodology.pdf and docs/roadmap.pdf from the Markdown sources.

Run:  python -m src.utils.make_docs
Uses headless Chromium via Playwright (pip install playwright && playwright install chromium).
If Playwright is missing it writes the styled .html files instead - open them and "Print -> Save as PDF".
"""
import os

import markdown

from src.constant import ROOT_DIR

CSS = """
body{font-family:Archivo,Helvetica,Arial,sans-serif;color:#1c2b3a;font-size:10.5pt;line-height:1.45;margin:0}
h1{font-size:20pt;margin:0 0 8pt} h2{font-size:13pt;margin:16pt 0 6pt;border-top:1px solid #cbd5d1;padding-top:8pt}
table{border-collapse:collapse;width:100%;font-size:9pt;margin:6pt 0} th,td{border:1px solid #cbd5d1;padding:3pt 5pt;text-align:left;vertical-align:top}
th{background:#eef2f0} code,pre{font-size:9pt;background:#eef2f0} pre{padding:6pt} p,li{max-width:none}
"""


def build(name):
    docs = os.path.join(ROOT_DIR, "docs")
    md = open(os.path.join(docs, f"{name}.md"), encoding="utf-8").read()
    font = os.path.join(ROOT_DIR, "static", "vendor", "fonts", "archivo-latin-standard-normal.woff2")
    html = (f"<html><head><meta charset='utf-8'><style>@font-face{{font-family:Archivo;src:url('file://{font}')}}"
            f"{CSS}</style></head><body>{markdown.markdown(md, extensions=['tables'])}</body></html>")
    html_path = os.path.join(docs, f"{name}.html")
    open(html_path, "w", encoding="utf-8").write(html)
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            pg.goto(f"file://{html_path}")
            pg.pdf(path=os.path.join(docs, f"{name}.pdf"), format="A4",
                   margin={"top": "16mm", "bottom": "16mm", "left": "16mm", "right": "16mm"},
                   landscape=(name == "roadmap"))
            b.close()
        os.remove(html_path)
        print(f"docs/{name}.pdf written")
    except Exception as e:
        print(f"PDF skipped ({e}); open docs/{name}.html and print to PDF")


if __name__ == "__main__":
    for n in ("methodology", "roadmap"):
        build(n)
