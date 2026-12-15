#!/bin/bash
# wait for p531dp commit run; submit on 12-09 UTC only if dp_audit.json has reason null, n_err 0, n_scored > 0
cd /c/Users/adity/Downloads/Enveda; export PYTHONUTF8=1
s=p531dp
until st=$(kaggle kernels status ditygr/casmi26-$s 2>&1 | grep -v Warning); echo "$st" | grep -qiE "complete|error|cancel"; do sleep 300; done
echo "$(date -u) $st"
echo "$st" | grep -qi complete || exit 1
mkdir -p work/runlogs/$s; kaggle kernels output ditygr/casmi26-$s -p work/runlogs/$s --file-pattern "dp_audit.json|.*\.log" 2>&1 | grep -v Warning | tail -2
python - <<'P' || { echo "audit check failed"; exit 1; }
import json; a=json.load(open('work/runlogs/p531dp/dp_audit.json'))
print({k: a.get(k) for k in ('session_h','n_tasks','n_scored','n_err',"n_fired","pool_median","n_san","dev","secs_median",'reason','errors')})
assert a.get("n_san", 0) > 0 and a.get("reason") is None and a.get('n_err', 1) == 0 and a.get('n_scored', 0) > 0
P
until [ "$(date -u +%Y%m%d)" -ge 20261209 ]; do sleep 600; done
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ditygr/casmi26-$s -v 3 -f submission.csv -m "p531dp [GPU]: p531s + deep same-formula PubChem rescoring (sanpier 500 -> CP 100 -> CP+V11), outsiders at ranks 2/4/6, rank 1 kept" 2>&1 | grep -v Warning
