"""Render docs/noise.svg from examples/noise_demo.py output (python docs/render_noise_chart.py)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = subprocess.run([sys.executable, "examples/noise_demo.py"], cwd=ROOT, capture_output=True, text=True).stdout
rows = [(m.group(1).strip(), float(m.group(2)), float(m.group(3)))
        for m in re.finditer(r"^(.+?)\s+leaky\s+([\d.]+)%\s+honest\s+([\d.]+)%", out, re.M)]
W, row_h, left, top = 900, 62, 330, 70
H = top + row_h * len(rows) + 50
x = lambda v: left + (W - left - 70) * v / 100
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
     'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
     f'<rect width="{W}" height="{H}" fill="#ffffff" rx="10"/>',
     '<text x="24" y="34" font-size="19" font-weight="700" fill="#1f2328">Accuracy on pure random noise</text>',
     '<text x="24" y="56" font-size="13" fill="#59636e">Labels carry no signal, so the honest answer is about 50%. '
     'Source: examples/noise_demo.py</text>']
# chance line
s.append(f'<line x1="{x(50)}" y1="{top - 6}" x2="{x(50)}" y2="{H - 38}" stroke="#59636e" stroke-dasharray="4 4"/>')
s.append(f'<text x="{x(50)}" y="{H - 22}" font-size="12" fill="#59636e" text-anchor="middle">chance (50%)</text>')
for i, (name, leaky, honest) in enumerate(rows):
    y0 = top + i * row_h
    s.append(f'<text x="24" y="{y0 + 26}" font-size="14" fill="#1f2328">{name}</text>')
    s.append(f'<rect x="{left}" y="{y0 + 6}" width="{x(leaky) - left}" height="20" rx="3" fill="#cf222e"/>')
    s.append(f'<text x="{x(leaky) + 6}" y="{y0 + 21}" font-size="13" font-weight="700" fill="#cf222e" stroke="#fff" stroke-width="3" paint-order="stroke">{leaky:.0f}%</text>')
    s.append(f'<rect x="{left}" y="{y0 + 30}" width="{x(honest) - left}" height="20" rx="3" fill="#1f883d"/>')
    s.append(f'<text x="{x(honest) + 6}" y="{y0 + 45}" font-size="13" font-weight="700" fill="#1f883d" stroke="#fff" stroke-width="3" paint-order="stroke">{honest:.0f}%</text>')
lx = W - 230
s.append(f'<rect x="{lx}" y="22" width="12" height="12" fill="#cf222e"/><text x="{lx + 18}" y="33" font-size="13" fill="#1f2328">with the mistake</text>')
s.append(f'<rect x="{lx}" y="42" width="12" height="12" fill="#1f883d"/><text x="{lx + 18}" y="53" font-size="13" fill="#1f2328">done correctly</text>')
s.append("</svg>")
(ROOT / "docs" / "noise.svg").write_text("\n".join(s))
print("wrote docs/noise.svg", rows)
