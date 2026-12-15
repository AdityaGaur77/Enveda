#!/bin/bash
# usage: submit_gated.sh <slug> <version> <msg>: wait for commit run, check dp_audit.json, then submit
cd /c/Users/adity/Downloads/Enveda; export PYTHONUTF8=1
s=$1; v=$2; msg=$3
until st=$(kaggle kernels status ditygr/casmi26-$s 2>&1 | grep -v Warning); echo "$st" | grep -qiE "complete|error|cancel"; do sleep 300; done
echo "$(date -u) $st"; echo "$st" | grep -qi complete || exit 1
mkdir -p work/runlogs/$s; kaggle kernels output ditygr/casmi26-$s -p work/runlogs/$s --file-pattern "dp_audit.json" 2>&1 | grep -v Warning | tail -1
S=$s python - <<'P' || { echo "audit check failed"; exit 1; }
import json, os; a=json.load(open('work/runlogs/%s/dp_audit.json' % os.environ['S']))
print({k: a.get(k) for k in ('session_h','n_tasks','n_scored','n_err','n_fired','pool_median','n_san','dev','secs_median','reason')})
assert a.get('n_san', 0) > 0 and a.get('reason') is None and a.get('n_err', 1) == 0 and a.get('n_scored', 0) > 0
P
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ditygr/casmi26-$s -v $v -f submission.csv -m "$msg" 2>&1 | grep -v Warning
