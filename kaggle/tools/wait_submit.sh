#!/bin/bash
# usage: wait_submit.sh <slug> <msg>  -- wait for an already-pushed kernel to finish, then submit v-latest output
cd /c/Users/adity/Downloads/Enveda; export PYTHONUTF8=1
s=$1; msg=$2; v=${3:-1}
until st=$(kaggle kernels status ditygr/casmi26-$s 2>&1 | grep -v Warning); echo "$st" | grep -qE "KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)"; do sleep 300; done
echo "$(date -u) $st"
echo "$st" | grep -q "KernelWorkerStatus.COMPLETE" && kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ditygr/casmi26-$s -v $v -f submission.csv -m "$msg" 2>&1 | grep -v Warning; true
