#!/bin/bash
# usage: after_two.sh -- wait until p531dpt and p531dvt finish, then push p531co2 + p531nl, wait, check audit, submit v1
cd /c/Users/adity/Downloads/Enveda; export PYTHONUTF8=1
st() { kaggle kernels status ditygr/casmi26-$1 2>&1 | grep -v Warning; }
done_() { st $1 | grep -qiE "complete|error|cancel"; }
until done_ p531dpt && done_ p531dvt; do sleep 300; done
echo "$(date -u) dpt+dvt finished"
run() {  # slug audit-file python-check msg
  s=$1
  until kaggle kernels push -p kaggle/$s 2>&1 | tee -a .overnight/after2_push_$s.txt | grep -q "successfully pushed"; do sleep 300; done
  echo "$(date -u) pushed $s"; sleep 600
  until x=$(st $s); echo "$x" | grep -qiE "complete|error|cancel"; do sleep 300; done
  echo "$(date -u) $s: $x"; echo "$x" | grep -qi complete || return 1
  mkdir -p work/runlogs/$s; kaggle kernels output ditygr/casmi26-$s -p work/runlogs/$s --file-pattern "$2" 2>&1 | grep -v Warning | tail -1
  S=$s F=$2 python -c "$3" || { echo "$(date -u) $s audit check failed: not submitted"; return 1; }
  for i in $(seq 1 48); do
    o=$(kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ditygr/casmi26-$s -v 1 -f submission.csv -m "$4" 2>&1 | grep -v Warning)
    echo "$(date -u) $s submit: $o"; echo "$o" | grep -qi "success" && return 0; sleep 3600
  done
}
run p531co2 dp_audit.json "import json,os;a=json.load(open('work/runlogs/%s/%s'%(os.environ['S'],os.environ['F'])));print({k:a.get(k) for k in ('n_tasks','n_scored','n_err','n_fired','n_v10_ok','pool_median','dev','secs_median','reason')});assert a.get('reason') is None and a.get('n_err',1)==0 and a.get('n_scored',0)>0" \
  "p531co2 [GPU]: p531dp4 deep stage on the COCONUT same-formula pool (0.25 CP + V10), WEAK group only, outsiders at ranks 2-11" &
run p531nl nl_audit.json "import json,os;a=json.load(open('work/runlogs/%s/%s'%(os.environ['S'],os.environ['F'])));print({k:a.get(k) for k in ('lists','lib','vt','in_pool','no_coco','pool_rows','n_fired','reason')});assert a.get('reason') is None and a.get('pool_rows',0)>0" \
  "p531nl [GPU]: p531s + leader not in the 710k v2 pool, no lib match, not VT -> best same-formula COCONUT member to rank 1" &
wait; echo "$(date -u) all done"
