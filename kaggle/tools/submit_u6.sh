#!/bin/bash
# p531u6: push after UTC midnight 12-11, wait for the commit, then submit ONLY if the 6/6 arm fired on <= 1 visible list
# (visible commit leaders are right 11/12, so a fire there is a false alarm).
cd /c/Users/adity/Downloads/Enveda; export PYTHONUTF8=1
until [ "$(date -u +%Y%m%d)" -ge 20261211 ]; do sleep 600; done; sleep 1200
until kaggle kernels push -p kaggle/p531u6 2>&1 | grep -q "successfully pushed"; do sleep 300; done; echo "pushed"
until st=$(kaggle kernels status ditygr/casmi26-p531u6 2>&1 | grep -v Warning); echo "$st" | grep -qiE "complete|error|cancel"; do sleep 300; done
echo "$st"; echo "$st" | grep -qi complete || exit 1
rm -rf work/runlogs/p531u6; mkdir -p work/runlogs/p531u6
kaggle kernels output ditygr/casmi26-p531u6 -p work/runlogs/p531u6 --file-pattern 'c2a_real_audit.json' >/dev/null 2>&1 || kaggle kernels output ditygr/casmi26-p531u6 -p work/runlogs/p531u6 >/dev/null 2>&1
n=$(python -c "import json;a=json.load(open('work/runlogs/p531u6/c2a_real_audit.json'));print(a['stats']['b'].get('fired',99), a['stats']['b'])")
echo "6/6 arm on visible: $n"
[ "${n%% *}" -le 1 ] && kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ditygr/casmi26-p531u6 -v 1 -f submission.csv -m "p531u6 [GPU]: p531s + 6/6 unanimous rank-1 swap on ICE-covered lists (ICE+GL+V10+V9+CP+V11 all prefer challenger, lib<0.825, cap 10)" 2>&1 | grep -v Warning || echo "GATE: not submitted"
