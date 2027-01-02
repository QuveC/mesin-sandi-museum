"""Reads the A/B evaluation (logs/ab_v1fc.log) and prints 'feats' if v1f (features) beats v1c (control) by >= 0.5 pt."""
import re, sys
txt = open('logs/ab_v1fc.log', encoding='utf-8', errors='replace').read()
cv = {m.group(1): float(m.group(2)) for m in re.finditer(r'(kebersamaan_v1[fc])/\w+\.pt\s.*?CV ([0-9.]+)', txt)}
f = max(v for k, v in cv.items() if k.endswith('v1f')) if any(k.endswith('v1f') for k in cv) else 0
c = max(v for k, v in cv.items() if k.endswith('v1c')) if any(k.endswith('v1c') for k in cv) else 0
print('feats' if f >= c + 0.005 else 'plain')
print(f'v1f {f:.4f} vs v1c {c:.4f}', file=sys.stderr)
