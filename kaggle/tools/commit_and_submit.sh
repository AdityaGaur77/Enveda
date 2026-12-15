#!/usr/bin/env bash
# Wait for a pushed Kaggle kernel version to finish, check its run manifest and log, then submit it.
# usage: commit_and_submit.sh <kernel-slug> <version> <message> [--no-submit]
# Submits only if the commit used a GPU, reported no engine errors, and wrote submission.csv.
set -u
SLUG="$1"; VER="$2"; MSG="$3"; MODE="${4:-}"
K="ditygr/$SLUG"
OUT="/c/Users/adity/Downloads/Enveda/work/out_${SLUG}_v${VER}"
COMP="enveda-CASMI26-molecule-id-mass-spectra"
mkdir -p "$OUT"

while true; do
  s=$(kaggle kernels status "$K" 2>&1)
  case "$s" in
    *RUNNING*|*QUEUED*) sleep 120 ;;
    *429*|*"Too Many"*) sleep 300 ;;
    *) echo "[$SLUG] $s"; break ;;
  esac
done

for attempt in 1 2 3 4 5 6; do
  kaggle kernels output "$K" -p "$OUT" --file-pattern "(submission\.csv|\.log|run_manifest\.json)$" > "$OUT/download.txt" 2>&1
  if [ -f "$OUT/submission.csv" ]; then break; fi
  echo "[$SLUG] output download failed (attempt $attempt): $(tail -1 "$OUT/download.txt")"
  sleep 300
done

python - "$OUT" "$SLUG" << 'EOF'
import json, os, re, sys
out, slug = sys.argv[1], sys.argv[2]
ok = True
man = os.path.join(out, 'run_manifest.json')
if os.path.exists(man):
    m = json.load(open(man))
    print(f'[{slug}] manifest: secs={m.get("secs")} gpu={m.get("gpu")} n_errors={m.get("n_errors")} merge={m.get("merge")}')
    if not m.get('gpu'):
        print(f'[{slug}] FAIL: no GPU'); ok = False
    if m.get('n_errors'):
        print(f'[{slug}] FAIL: engine errors'); ok = False
else:
    print(f'[{slug}] FAIL: no run_manifest.json'); ok = False
logs = [f for f in os.listdir(out) if f.endswith('.log')]
if logs:
    txt = open(os.path.join(out, logs[0]), encoding='utf-8', errors='ignore').read()
    try:
        txt = ''.join(e.get('data', '') for e in json.loads(txt))
    except Exception:
        pass
    for line in txt.splitlines():
        if re.search(r'Traceback|Error|FAILED|exp_|fused|cuda unavailable|status', line):
            print(f'[{slug}] log: {line[:220]}')
if not os.path.exists(os.path.join(out, 'submission.csv')):
    print(f'[{slug}] FAIL: no submission.csv'); ok = False
open(os.path.join(out, 'CHECK_OK' if ok else 'CHECK_FAIL'), 'w').write('')
EOF

if [ -f "$OUT/CHECK_OK" ] && [ "$MODE" != "--no-submit" ]; then
  kaggle competitions submit "$COMP" -k "$K" -v "$VER" -f submission.csv -m "$MSG" 2>&1 | tail -2
  echo "[$SLUG] SUBMITTED v$VER: $MSG"
else
  echo "[$SLUG] NOT submitted (check failed or --no-submit)"
fi
