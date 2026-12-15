"""Pull every timing-bearing record out of the CPU p500 run and the GPU siblings."""
import json
import re
from pathlib import Path

ROOTS = [
    Path(r'C:\Users\adity\AppData\Local\Temp\opencode\kout'),
    Path(r'C:\Users\adity\AppData\Local\Temp\opencode\cpu_out'),
]
out = []
for root in ROOTS:
    if not root.is_dir():
        out.append(f'## MISSING {root}')
        continue
    for log in sorted(root.rglob('*.log')):
        txt = log.read_text(encoding='utf-8', errors='replace')
        out.append(f'\n{"="*100}\n===== {log}  ({len(txt.splitlines())} lines, {len(txt)} chars)')
        for ln in txt.splitlines():
            # decode the {"stream_name":..,"data":".."} wrapper
            m = re.search(r'"data":"(.*)"\}\s*$', ln)
            body = m.group(1) if m else ln
            body = body.encode('utf-8').decode('unicode_escape', 'replace')
            body = body.replace('\n', ' ')
            if re.search(r'wall_s|total_s|elapsed|seconds|_s ["\']?\d|dev["\']?\s*:|device|on cpu|\[vt\]|\[vcat\]|VT OVERLAY|\[p5tail\]|\[ice|\[gl |scored|per_s|min\b|h\b', body, re.I):
                out.append(f'  t={ln[:18]:>18}  {body[:600]}')

Path('analysis/deepseek/work/cpu_timings.txt').write_text('\n'.join(out) + '\n', encoding='utf-8')
print(f'{len(out)} lines -> work/cpu_timings.txt')
