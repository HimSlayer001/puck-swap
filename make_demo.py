"""Bundle recorded paths into one HTML file and create a static README figure."""
import csv
import json
from pathlib import Path
import statistics

root = Path(__file__).resolve().parent
with (root / 'results/policy.csv').open() as f:
    rows = list(csv.DictReader(f))
table = ''
for pct in ['0', '10', '50']:
    group = [r for r in rows if r['swap_pct'] == pct]
    table += f'<tr><td>{pct}%</td>'
    for k in ['left', 'right', 'all_four']:
        val = statistics.mean(float(r[k]) for r in group)
        table += f'<td>{val:.1%}</td>'
    table += '</tr>'
raw = (root / 'results/paths.json').read_text()
data = json.loads(raw)
assert len(data) == 1800
template = (root / 'demo.template.html').read_text()
html = template.replace('__TRACES__', raw).replace('__TABLE__', table)
(root / 'demo.html').write_text(html)

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 332" font-family="Arial,sans-serif">',
       '<rect width="860" height="332" rx="16" fill="#eff5f2"/>']
def label(x, y, s, size, color='#1a343b'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="middle">{s}</text>')

label(430, 32, '“Push blue”   ·   identical starting positions', 21)
for i, pct in enumerate([0, 50]):
    entry = data[f'18/{pct}/1/1']
    cx = 219 + i*422
    label(cx, 62, ['Red always left in training', 'Balanced training'][i], 16)
    xy = lambda p: (cx + p[0]*560, 166-p[1]*560)
    path = entry['path']
    for k, color in enumerate(['#126e62', '#c44237', '#275eb7']):
        points = [xy(row[k]) for row in path]
        values = ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        svg.append(f'<polyline points="{values}" fill="none" stroke="{color}" stroke-width="3"/>')
        for j, (x,y) in enumerate([points[0], points[-1]]):
            fill = 'none' if j == 0 else color
            radius = 8.9 if k == 0 else 13.4
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{fill}" stroke="{color}"/>')
        if k:
            label(round(x, 2), round(y+4, 2), ['','R','B'][k], 12, 'white')
    label(cx, 306, {'wrong':'Wrong puck', 'success':'Success'}[entry['status']], 18,
          ['#a04428','#126e62'][i])
svg += ['<path d="M430 54V310" stroke="#bbcfc6"/>','</svg>']
(root / 'example.svg').write_text('\n'.join(svg)+'\n')
