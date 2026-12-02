"""Summarize completed ablation results using medians across seeds."""
import json
import statistics
import sys
from pathlib import Path

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('h_ablation')
rows=json.loads((root/'metrics.json').read_text())
keys=['seconds','validation_ybe','relative_ybe_mean','relative_ybe_max','regularity','hamiltonian','projective_error_mean','projective_error_max','scalar_P_distance_mean','learned_scale_projective_error']
lines=['Hamiltonian loss ablation: observed results',
       'CPU, one thread; symmetry-adapted model; 5000 steps per run.',
       'Modes change the learning objective, so raw total losses are not comparable.',
       'validation_total in raw metrics always includes the target H diagnostic, even when H was not trained.',
       'projective_error_mean uses the fixed original c=1 XXX target.',
       'learned_scale_projective_error uses the learned complex c for each run.',
       'Neither error alone establishes all physical constraints.','']
for mode in ['full','no_h','repulsion']:
    subset=[r for r in rows if r['mode']==mode]
    lines.append(mode+' / seeds '+str([r['seed'] for r in subset]))
    for key in keys:
        vals=[r[key] for r in subset]
        lines.append(f'  {key}: median={statistics.median(vals):.8g}, range=[{min(vals):.8g}, {max(vals):.8g}]')
    for r in subset:
        lines.append(f"  seed {r['seed']}: c={r['c_real']:.6g}{r['c_imag']:+.6g}i, d={r['shift_real']:.6g}{r['shift_imag']:+.6g}i")
    lines.append('')
text='\n'.join(lines)
(root/'summary.txt').write_text(text,encoding='utf-8')
print(text)
