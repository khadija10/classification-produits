"""Outils communs aux rapports : formats FR, figures matplotlib en base64, gabarit HTML -> PDF (Chrome headless)."""
import base64
import io
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def nb(x, d=0):
    if x is None or isinstance(x, str):
        return x or "–"
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def eur(x, d=0):
    return nb(x, d) + " €" if not isinstance(x, str) else x


def pct(x, d=1):
    return nb(x * 100, d) + " %" if not isinstance(x, str) else x


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def table(head, rows, cls="", align=None):
    h = "".join(f"<th>{x}</th>" for x in head)
    body = ""
    for r in rows:
        tr_cls = ""
        if isinstance(r, tuple) and len(r) == 2 and isinstance(r[0], list):
            r, tr_cls = r
        body += f'<tr class="{tr_cls}">' + "".join(
            f'<td class="{"l" if (j == 0 or (align and align[j] == "l")) else "r"}">{x}</td>' for j, x in enumerate(r)) + "</tr>"
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


CSS = """
@page { size: A4; margin: 15mm 15mm 16mm 15mm;
  @bottom-right { content: counter(page) " / " counter(pages); font: 8pt Arial; color: #777; } }
* { box-sizing: border-box; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.6pt; line-height: 1.38; color: #191919; margin: 0; }
h1 { font-size: 19pt; color: #003D2E; margin: 0 0 2mm 0; }
h2 { font-size: 12.5pt; color: #003D2E; border-bottom: 1.5px solid #00a07a; padding-bottom: 1mm; margin: 5mm 0 2.5mm 0; break-after: avoid; }
h3 { font-size: 10.5pt; color: #0b5c46; margin: 3.5mm 0 1.5mm 0; break-after: avoid; }
p { margin: 0 0 2mm 0; text-align: justify; }
ul { margin: 0 0 2mm 0; padding-left: 5mm; } li { margin-bottom: 0.8mm; }
.cover { background: #003D2E; color: #fff; padding: 6mm 7mm; margin-bottom: 4mm; }
.cover h1 { color: #fff; } .cover .sub { color: #9fe8d2; font-size: 10pt; }
.meta { font-size: 8.5pt; color: #cfeee4; margin-top: 2mm; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 3mm 0 3mm 0; }
.kpi { border: 1px solid #cfe3dc; border-left: 4px solid #00a07a; padding: 2.2mm 3mm; background: #f6fbf9; }
.kpi .v { font-size: 15pt; font-weight: bold; color: #003D2E; } .kpi .l { font-size: 8pt; color: #555; }
table { border-collapse: collapse; width: 100%; margin: 1.5mm 0 3mm 0; font-size: 8.4pt; break-inside: avoid; }
th { background: #003D2E; color: #fff; padding: 1.3mm 1.8mm; text-align: center; font-weight: bold; }
td { border-bottom: 1px solid #e3e3e3; padding: 1.1mm 1.8mm; vertical-align: top; }
td.r { text-align: right; white-space: nowrap; } td.l { text-align: left; }
tr.tot td { font-weight: bold; background: #eef3f1; } tr.sec td { background: #e3f1ea; font-weight: bold; color: #0b5c46; }
.small { font-size: 8pt; color: #555; }
.box { border: 1px solid #cfe3dc; background: #f6fbf9; padding: 2.5mm 3.5mm; margin: 2mm 0 3mm 0; break-inside: avoid; }
.warn { border-left: 4px solid #f2a600; background: #fffaf0; border-color: #f5dfae; }
.fig { text-align: center; margin: 1mm 0 2mm 0; break-inside: avoid; } .fig img { max-width: 100%; }
.cap { font-size: 7.8pt; color: #666; text-align: center; margin-top: 0.5mm; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 4mm; align-items: start; }
.pb { break-before: page; }
table.brk { break-inside: auto; } table.brk tr { break-inside: avoid; }
table.hyp td.r { white-space: normal; text-align: center; } table.hyp td:first-child { width: 24%; } table.hyp td:last-child { width: 34%; }
table.hyp td.r { width: 14%; } table.hyp { font-size: 8pt; }
table.tight { font-size: 7.7pt; } table.tight td { padding: 0.6mm 1.4mm; line-height: 1.25; }
.src { font-size: 7.4pt; color: #555; } .src a { color: #1F4E79; text-decoration: none; }
/* architecture */
.arch { display: grid; grid-template-columns: 1fr 1.25fr 1fr; gap: 2.5mm; font-size: 7.8pt; margin: 2mm 0; }
.lane { border: 1.2px dashed #9bc9b8; border-radius: 2mm; padding: 2mm; background: #fbfefd; }
.lane h4 { margin: 0 0 1.5mm 0; font-size: 8.2pt; color: #003D2E; text-align: center; }
.node { border: 1px solid #b7d7cb; border-radius: 1.5mm; padding: 1.4mm 2mm; margin-bottom: 1.6mm; background: #fff; }
.node b { color: #003D2E; } .node .t { color: #777; font-size: 7.2pt; }
.node.llm { border-color: #f47230; background: #fff6f1; } .node.ext { border-color: #bbb; background: #f6f6f6; }
"""


def html_doc(title, body):
    return f'<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>'


def to_pdf(html_path, pdf_path):
    subprocess.run([_chrome(), "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", f"file://{html_path}"], check=True, capture_output=True, timeout=120)


def _chrome():
    import shutil

    for name in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(name):
            return name
    raise RuntimeError("Google Chrome ou Chromium est nécessaire pour l'export PDF")


def img(path):
    """Image PNG d'un fichier, encodée en base64 pour l'intégrer au HTML."""
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()
