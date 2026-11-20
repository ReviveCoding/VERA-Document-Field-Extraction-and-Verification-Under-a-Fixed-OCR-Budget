"""Typeset the Korean report offline. No model execution or dataset access."""
from pathlib import Path
import subprocess
import sys
import base64
import io
import re
from html import escape, unescape
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from weasyprint import HTML

base = Path(__file__).resolve().parents[1]
stem = "VERA_Internal_Experiments_and_10_Loops_KO"
src = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base / "outputs" / f"{stem}.md"
title = src.read_text().splitlines()[0].removeprefix("# ")
dest = src.with_suffix(".pdf")
body = subprocess.check_output(
    ["pandoc", "-f", "markdown+tex_math_dollars", "-t", "html5", "--mathjax",
     "--wrap=none", "--section-divs", str(src)],
    text=True,
)
css = """
@page {
  size: A4;
  margin: 16mm 16.8mm 19mm;
  @bottom-left {content: "VERA   /   연구 기록"; font: 8pt "Noto Sans CJK KR"; color:#496169;}
  @bottom-right {content: counter(page) " / " counter(pages); font: 8pt "Noto Sans CJK KR"; color:#496169;}
}
html {font-family:"Noto Sans CJK KR",sans-serif; font-size:10.2pt; line-height:1.56; color:#1d282d; word-break:keep-all; overflow-wrap:anywhere; line-break:strict;}
body {margin:0;}
body > section.level1 + section.level1 {break-before:page;}
section.level3[id^="loop-20"] {break-inside:auto;}
h1,h2,h3 {break-after:avoid; page-break-after:avoid; line-height:1.36;}
h1 {font-size:25pt; font-weight:700; color:#123f48; margin:0 0 5mm; letter-spacing:-.6pt;}
h2 {font-size:17.2pt; color:#164651; margin:0 0 4mm; padding-top:2mm; border-top:1pt solid #59848a;}
h3 {font-size:13pt; color:#20555e; margin:5mm 0 2.5mm;}
p {margin:0 0 2.35mm; orphans:2; widows:2;}
h1+p {color:#4a6268; font-size:10pt; margin-bottom:7mm;}
section.level2 {margin-top:7mm;}
section.level2:not(:first-of-type) {break-before:page;}
section.level2:first-of-type {margin-top:4mm;}
section.level3 {margin-top:3mm;}
section.level3[id^="loop-"] {break-inside:avoid;}
section.level3[id^="loop-3."], section.level3[id^="loop-5."],
section.level3[id^="loop-7."], section.level3[id^="loop-9."] {break-before:page;}
table {border-collapse:collapse; table-layout:fixed; width:100%; font-size:9pt; line-height:1.44; margin:3mm 0 3.5mm; word-break:normal;}
thead {display:table-header-group; background:#e5eff0;}
tr {break-inside:avoid;}
th {color:#163c44; font-weight:700; text-align:left;}
td,th {padding:1.45mm 1.8mm; vertical-align:top; border-bottom:.5pt solid #cad8da;}
table tr > :first-child {width:19%; font-weight:550;}
table tr > :nth-child(2) {width:auto;}
table tr > :last-child {width:auto;}
section[id^="loop-10"] table {table-layout:fixed; font-size:8.9pt;}
section[id^="loop-10"] table tr > :first-child {width:20%;}
section[id^="기존-f1f10"] table, section[id^="부록"] table {font-size:8.8pt; line-height:1.34;}
section[id^="기존-f1f10"] th, section[id^="기존-f1f10"] td,
section[id^="부록"] th, section[id^="부록"] td {padding:1.15mm 1.65mm;}
caption {text-align:left;}
a {color:#145f70; text-underline-offset:.12em;}
img.inline-math {max-width:100%;}
.display-math {display:block; text-align:center; margin:3mm 0;}
.display-math img {max-width:100%;}
"""
if src.stem == "VERA_Final_Design_and_Measured_Results_KO":
    css += """
    section.level2:not(:first-of-type) {break-before:auto; margin-top:5mm;}
    table {margin:2.5mm 0 3mm;}
    """
def equation(match):
    mode, original = match.groups()
    expr = " ".join(unescape(re.sub("<[^>]+>", "", original)).strip()[2:-2].split())
    expr = re.sub(r"\\mathbb\s+E",r"\\mathbb{E}",expr)
    expr = re.sub(r"\\le(?![a-zA-Z])",r"\\leq",expr)
    expr = expr.replace(r"\lor",r"\vee")
    svg = io.BytesIO()
    size = 10 if mode=="inline" else 12
    depth = mathtext.math_to_image("$"+expr+"$", svg, format="svg", dpi=96,
                                   prop=FontProperties(size=size), color="#20353c")
    img = base64.b64encode(svg.getvalue()).decode()
    img_tag = f'<img class="inline-math" alt="{escape(expr,quote=True)}" style="vertical-align:-{depth:.1f}pt" src="data:image/svg+xml;base64,{img}">'
    return img_tag if mode=="inline" else '<span class="display-math">'+img_tag+'</span>'

body=re.sub(r'<span class="math (inline|display)">(.*?)</span>',equation,body,flags=re.S)
def column_widths(match):
    count=match.group(0).count("<col ")
    widths={2:(24,76),3:(18,41,41),5:(20,20,20,20,20)}.get(count)
    if not widths:
        return match.group(0)
    return "<colgroup>"+"".join(f'<col style="width:{w}%">' for w in widths)+"</colgroup>"
body=re.sub(r"<colgroup>.*?</colgroup>",column_widths,body,flags=re.S)
doc = "<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>" + escape(title) + "</title><style>"+css+"</style></head><body>"+body+"</body></html>"
HTML(string=doc).write_pdf(str(dest))
print(dest.name, dest.stat().st_size)
