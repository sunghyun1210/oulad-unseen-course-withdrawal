"""Step 25: render report/report.html to the 4-page IEEE-style PDF with headless Edge and check the page count.

usage: python s25_build_report.py            (writes report/Lee_SungHyun_Project.pdf and report/preview_pN.png)
"""
import subprocess
import sys
from pathlib import Path

import fitz  # pymupdf

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "report"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
pdf = REP / "Lee_SungHyun_Project.pdf"
subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                (REP / "report.html").as_uri()], check=True, capture_output=True, timeout=180)
doc = fitz.open(pdf)
print("pages:", len(doc))
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=80).save(REP / f"preview_p{i}.png")
    words = len(page.get_text().split())
    print(f"page {i}: {words} words")
