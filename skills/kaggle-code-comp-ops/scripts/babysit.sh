#!/bin/bash
# Push kernels one after another as accelerator slots free up, watch each run, submit each output ONCE.
#
# usage:  COMP=<competition-slug> OWNER=<kaggle-user> bash babysit.sh plan.txt   (run detached, log to a file)
#         bash babysit.sh --selftest
# plan.txt: one line per kernel: <kernel_dir>|<submit message>|<version or "new">
#   "new"  = push it now (retry while the 2-GPU / 5-CPU session cap is hit), then watch the pushed version
#   <N>    = already pushed/started by hand as version N: only watch and submit that version
#
# What it guards against (each one cost a real slot or a lost night in CASMI26):
# - a network traceback contains the word "Error"; a loose grep read that as "run failed" and ended the watch.
#   Only the exact token KernelWorkerStatus.<STATE> is trusted here.
# - submitting version 1 when the run that finished is version 2 (a hand re-run makes a new version).
# - a run stuck in QUEUED for hours: after STUCK_MIN it re-pushes; if the push is refused it builds a
#   copy <dir>x (new slug, id_no dropped) and pushes that. The CLI cannot cancel a queued run - say so.
# - one ERROR (infra) is retried once; a second ERROR stops that kernel (a code bug repeats).
# Needs: kaggle CLI logged in; PYTHONUTF8=1 on Windows (push dies on a 'charmap' error without it).
export PYTHONUTF8=1
POLL=${POLL:-300}; STUCK_MIN=${STUCK_MIN:-45}
log(){ echo "$(date -u '+%m-%d %H:%M') $*"; }
state(){ grep -oE 'KernelWorkerStatus\.[A-Z_]+' <<<"$1" | head -1 | sed 's/KernelWorkerStatus\.//'; }
ver(){ v=$(grep -oiE 'version [0-9]+' <<<"$1" | grep -oE '[0-9]+' | head -1); echo "${v:-$2}"; }

if [ "$1" = "--selftest" ]; then
  [ "$(state 'ditygr/x has status "KernelWorkerStatus.QUEUED"')" = QUEUED ] || { echo FAIL1; exit 1; }
  [ -z "$(state 'requests.exceptions.SSLError: Max retries exceeded ... Error')" ] || { echo FAIL2; exit 1; }
  [ "$(ver 'Kernel version 3 successfully pushed.' 1)" = 3 ] || { echo FAIL3; exit 1; }
  [ "$(ver 'garbled' 7)" = 7 ] || { echo FAIL4; exit 1; }
  echo "selftest ok"; exit 0
fi
: "${COMP:?set COMP}"; : "${OWNER:?set OWNER}"; PLAN=${1:?plan file}

slug_of(){ python -c "import json,sys;print(json.load(open(sys.argv[1]+'/kernel-metadata.json'))['id'])" "$1"; }
mkcopy(){ d=$1; c=${d%/}x; [ -d "$c" ] && { echo "$c"; return; }; cp -r "$d" "$c"
  python - "$c" "$OWNER" <<'PY'
import json,os,sys; c,o=sys.argv[1],sys.argv[2]; s=os.path.basename(os.path.normpath(c))
nb=[f for f in os.listdir(c) if f.endswith('.ipynb')][0]; os.rename(os.path.join(c,nb),os.path.join(c,s+'.ipynb'))
p=os.path.join(c,'kernel-metadata.json'); m=json.load(open(p)); m.pop('id_no',None)
m.update(id=f'{o}/{s}',title=s,code_file=s+'.ipynb'); json.dump(m,open(p,'w'),indent=1)
PY
  echo "$c"; }
push_until_ok(){ while true; do out=$(kaggle kernels push -p "$1" 2>&1)
  grep -q successfully <<<"$out" && { ver "$out" 1; return; }
  log "$1 push wait: $(grep -v Warning <<<"$out" | tail -1 | cut -c1-120)" >&2; sleep "$POLL"; done; }

watch(){ d=$1; msg=$2; v=$3; q=0; e=0; id=$(slug_of "$d")
  while true; do
    st=$(state "$(kaggle kernels status "$id" 2>&1)")
    case "$st" in
      COMPLETE) log "$id v$v COMPLETE -> submit"
                kaggle competitions submit "$COMP" -k "$id" -v "$v" -f submission.csv -m "$msg" 2>&1 | grep -v Warning; return;;
      ERROR|CANCEL*) e=$((e+1)); log "$id v$v $st (#$e)"; [ $e -ge 2 ] && { log "$id: 2 errors, giving up (likely a code bug)"; return; }
                v=$(push_until_ok "$d"); log "$id re-pushed v$v"; q=0;;
      QUEUED) q=$((q+1)); if [ $((q*POLL/60)) -ge "$STUCK_MIN" ]; then
                out=$(kaggle kernels push -p "$d" 2>&1)
                if grep -q successfully <<<"$out"; then v=$(ver "$out" $((v+1))); log "$id stuck -> re-pushed v$v"; q=0
                else c=$(mkcopy "$d"); out=$(kaggle kernels push -p "$c" 2>&1)
                  if grep -q successfully <<<"$out"; then d=$c; id=$(slug_of "$d"); v=$(ver "$out" 1); log "switched to copy $id v$v"; q=0
                  else log "$id stuck and copy push refused: $(grep -v Warning <<<"$out" | tail -1 | cut -c1-100) - cancel it on the website"; fi
                fi; fi;;
      RUNNING) q=0;;
      *) log "$id status unreadable (network?) - keep watching";;
    esac
    sleep "$POLL"
  done; }

while IFS='|' read -r d msg v; do
  [ -z "$d" ] && continue
  if [ "$v" = new ]; then v=$(push_until_ok "$d"); log "pushed $d v$v"; sleep 90; fi
  watch "$d" "$msg" "$v" &
done < "$PLAN"
wait; log "all done"
