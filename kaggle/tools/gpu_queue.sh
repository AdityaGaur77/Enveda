#!/bin/bash
# usage: gpu_queue.sh <slug> <msg> [push]  -- optionally push (retry while GPU slots full), wait, submit v1
cd /c/Users/adity/Downloads/Enveda; export PYTHONUTF8=1
s=$1; msg=$2
if [ "$3" = push ]; then until kaggle kernels push -p kaggle/$s 2>&1 | grep -q "successfully pushed"; do sleep 300; done; echo "pushed $s"; fi
until st=$(kaggle kernels status ditygr/casmi26-$s 2>&1 | grep -v Warning); echo "$st" | grep -qiE "complete|error|cancel"; do sleep 300; done
echo "$st"
echo "$st" | grep -qi complete && kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ditygr/casmi26-$s -v 1 -f submission.csv -m "$msg" 2>&1 | grep -v Warning; true
