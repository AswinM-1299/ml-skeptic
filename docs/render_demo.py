"""Render docs/demo.svg from real scanner output (python docs/render_demo.py)."""
import html
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = subprocess.run([sys.executable, "src/ml_skeptic/scanner.py", "examples/leaky_pipeline.py", "--no-color",
                      "--fail-on", "never"], cwd=ROOT, capture_output=True, text=True).stdout.rstrip().split("\n")
lines = [("$ ", "ml-skeptic examples/leaky_pipeline.py", "cmd")]
for l in out:
    if l.startswith("    fix:"):
        continue  # keep the image compact; fixes are in the text output
    lines.append(("", l, "plain"))

W, LH, PAD = 980, 19, 18
H = 46 + LH * len(lines) + PAD
C = {"bg": "#0d1117", "bar": "#161b22", "fg": "#c9d1d9", "dim": "#8b949e", "err": "#ff7b72", "warn": "#e3b341",
     "info": "#79c0ff", "loc": "#f0f6fc", "ok": "#7ee787", "prompt": "#7ee787"}
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="13">',
       f'<rect width="{W}" height="{H}" rx="10" fill="{C["bg"]}"/>',
       f'<rect width="{W}" height="32" rx="10" fill="{C["bar"]}"/><rect y="22" width="{W}" height="10" fill="{C["bar"]}"/>',
       '<circle cx="20" cy="16" r="6" fill="#ff5f56"/><circle cx="40" cy="16" r="6" fill="#ffbd2e"/>'
       '<circle cx="60" cy="16" r="6" fill="#27c93f"/>',
       f'<text x="{W // 2}" y="21" fill="{C["dim"]}" text-anchor="middle">ml-skeptic</text>']
y = 52
for prefix, text, kind in lines:
    t = html.escape(text)
    if kind == "cmd":
        svg.append(f'<text x="{PAD}" y="{y}" xml:space="preserve"><tspan fill="{C["prompt"]}">{prefix}</tspan>'
                   f'<tspan fill="{C["loc"]}">{t}</tspan></text>')
    elif any(s in text for s in (" ERROR ", " WARNING ", " INFO ")):
        for sev, col in ((" ERROR ", C["err"]), (" WARNING ", C["warn"]), (" INFO ", C["info"])):
            if sev in text:
                loc, rest = text.split(sev, 1)
                rid, title = rest.split(" ", 1)
                svg.append(f'<text x="{PAD}" y="{y}" xml:space="preserve"><tspan fill="{C["loc"]}" font-weight="bold">{html.escape(loc)}</tspan>'
                           f'<tspan fill="{col}" font-weight="bold">{html.escape(sev)}</tspan>'
                           f'<tspan fill="{col}">{html.escape(rid)} </tspan><tspan fill="{C["fg"]}">{html.escape(title)}</tspan></text>')
                break
    elif text.strip().startswith(">"):
        svg.append(f'<text x="{PAD}" y="{y}" fill="{C["dim"]}" xml:space="preserve">{t}</text>')
    elif "scanned" in text:
        svg.append(f'<text x="{PAD}" y="{y}" fill="{C["loc"]}" font-weight="bold">{t}</text>')
    else:
        svg.append(f'<text x="{PAD}" y="{y}" fill="{C["fg"]}" xml:space="preserve">{t}</text>')
    y += LH
svg.append("</svg>")
(ROOT / "docs" / "demo.svg").write_text("\n".join(svg))
print("wrote docs/demo.svg", len(lines), "lines")
