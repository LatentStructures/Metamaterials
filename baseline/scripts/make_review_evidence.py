#!/usr/bin/env python3
import json
from pathlib import Path

paths = [
    Path('outputs/final_acceptance_v1f/summary.json'),
    Path('outputs/final_acceptance/summary.json'),
]
out = Path('REVIEW_EVIDENCE.md')
lines = []
lines.append('# Review Evidence (copy/paste for slides)\n\n')
lines.append('Source: PROJECT.md §8, outputs/final_acceptance*/summary.json, data/manifest.parquet\n\n')

for p in paths:
    if not p.exists(): 
        continue
    lines.append(f'## {p}\n')
    try:
        d = json.load(open(p))
        for i,x in enumerate(d):
            lines.append(f"- [{i}] {x.get('label')}: n={x['total_samples']} validity={x['validity_rate']:.3f} FEA_fail={x['fea_failures']} | E R²={x.get('E_r2'):.3f} ρ R²={x.get('rho_r2'):.3f} ν R²={x.get('nu_r2'):.3f} | fail_reasons={x.get('failure_reasons')}\n")
        lines.append('\n')
    except Exception as e:
        lines.append(f'ERROR: {e}\n\n')
try:
    lines.append('## Duplicates (data/manifest.parquet)\n')
    lines.append(open('outputs/review/dup_audit.txt').read() + '\n')
except Exception as e:
    lines.append(f'(dup_audit missing) {e}\n')
open(out,'w').write(''.join(lines))
