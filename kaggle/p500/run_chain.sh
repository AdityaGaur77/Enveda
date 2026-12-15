#!/bin/bash
# Usage: run_chain.sh <wait_for_kernel_slug> <variant_dir> "<submit message>"
# Waits until wait_for kernel finishes (frees a GPU slot), pushes the variant, waits, submits, prints the score.
export PYTHONUTF8=1; C=enveda-CASMI26-molecule-id-mass-spectra; W=$1; D=$2; MSG=$3
st(){ kaggle kernels status ditygr/$1 2>/dev/null | grep -o 'Status\.[A-Z_]*'; }
until st $W | grep -qE 'COMPLETE|ERROR|CANCEL'; do sleep 180; done
cd /c/Users/adity/Downloads/Enveda/kaggle/$D || exit 2
k=$(python -c "import json;print(json.load(open('kernel-metadata.json'))['id'].split('/')[1])")
kaggle kernels push -p . 2>&1 | grep -v outdated | tail -1; sleep 120
until s=$(st $k); echo "$s" | grep -qE 'COMPLETE|ERROR|CANCEL'; do sleep 180; done; echo "$k $s $(date -u)"
echo "$s" | grep -q COMPLETE || exit 3
kaggle competitions submit $C -k ditygr/$k -v 1 -f submission.csv -m "$MSG" 2>&1 | grep -v outdated | tail -1
sleep 60; while kaggle competitions submissions $C 2>/dev/null | grep -F "${MSG:0:30}" | grep -q PENDING; do sleep 120; done
kaggle competitions submissions $C 2>/dev/null | grep -F "${MSG:0:30}" | grep -oE 'SubmissionStatus\.[A-Z]+ +[0-9.]*'
