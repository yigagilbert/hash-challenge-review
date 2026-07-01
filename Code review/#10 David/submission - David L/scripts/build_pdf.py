"""Render DOCUMENTATION.md -> DOCUMENTATION.pdf (markdown -> HTML -> weasyprint).

No LaTeX/mermaid needed. Usage:  python build_pdf.py
"""
from __future__ import annotations

from pathlib import Path

import markdown
from weasyprint import HTML

SOLUTION = Path(__file__).resolve().parents[1]
SRC = SOLUTION / "DOCUMENTATION.md"
OUT = SOLUTION / "DOCUMENTATION.pdf"

CSS = """
@page {
    size: A4; margin: 1.6cm 1.5cm 1.7cm 1.5cm;
    @bottom-center { content: counter(page) " / " counter(pages);
                     font: 8pt 'DejaVu Sans', sans-serif; color: #888; }
}
body { font-family: 'DejaVu Sans', 'Liberation Sans', sans-serif;
       font-size: 9.6pt; line-height: 1.4; color: #1a1a1a; }
h1 { font-size: 17pt; margin: 0 0 .3em; padding-bottom: .2em;
     border-bottom: 2px solid #333; }
h2 { font-size: 12.5pt; margin: 1.15em 0 .4em; padding-bottom: .12em;
     border-bottom: 1px solid #ccc; page-break-after: avoid; }
h3 { font-size: 10.5pt; margin: .85em 0 .3em; color: #222; page-break-after: avoid; }
p, li { margin: .3em 0; }
strong { color: #000; }
a { color: #0a58ca; text-decoration: none; }
hr { border: 0; border-top: 1px solid #ddd; margin: 1em 0; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.4pt;
       background: #f2f3f5; padding: 0 2px; border-radius: 2px; }
pre { background: #f6f8fa; border: 1px solid #e3e6ea; border-radius: 4px;
      padding: 7px 9px; font-size: 7.6pt; line-height: 1.18; white-space: pre;
      page-break-inside: avoid; }
pre code { background: none; font-size: 7.6pt; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: .5em 0; font-size: 8.6pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #c2c7cd; padding: 3px 6px; text-align: left;
         vertical-align: top; }
th { background: #eceef1; }
tr:nth-child(even) td { background: #fafbfc; }
"""


def main():
    text = SRC.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    HTML(string=html, base_url=str(SOLUTION)).write_pdf(str(OUT))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
