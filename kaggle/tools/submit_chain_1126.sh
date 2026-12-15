#!/usr/bin/env bash
# 2026-11-26 chain (detached; log: kaggle/submit_chain_1126.log).
# Pushes lpg1 / lpj1 when a GPU slot frees, then after 00:00 UTC 11-26 submits nbe25, nbe50, kmax15, lpg1, lpj1.
export PYTHONUTF8=1
C=enveda-CASMI26-molecule-id-mass-spectra
K=/c/Users/adity/Downloads/Enveda/kaggle
st() { kaggle kernels status ditygr/casmi26-$1 2>/dev/null | grep -o 'Status\.[A-Z_]*'; }
waitk() { sleep 60; until st $1 | grep -qE 'COMPLETE|ERROR|CANCEL'; do sleep 180; done; echo "$(date -u) $1 $(st $1)"; }
push() {  # retries while both GPU slots are busy
  for i in $(seq 1 40); do
    r=$(cd $K/$1 && kaggle kernels push -p . 2>&1 | grep -v outdated | tail -1)
    echo "$r" | grep -q successfully && { echo "$(date -u) PUSHED $1"; return; }
    sleep 300
  done; echo "$(date -u) PUSH FAILED $1: $r"
}
sub() {  # sub <slug> <message>; retries on network errors, confirms by message prefix
  st $1 | grep -q COMPLETE || { echo "$(date -u) SKIP $1 (not COMPLETE)"; return; }
  for i in 1 2 3 4 5 6; do
    kaggle competitions submit $C -k ditygr/casmi26-$1 -v 1 -f submission.csv -m "$2" >/dev/null 2>&1; sleep 30
    kaggle competitions submissions $C 2>/dev/null | grep -qF "${2:0:30}" && { echo "$(date -u) SUBMITTED $1"; return; }
    sleep 120
  done; echo "$(date -u) SUBMIT FAILED $1"
}
echo "$(date -u) chain start"
waitk vt509-nist-nbe50; push vt509-nist-lpg1
waitk vt509-nist-kmax15; push vt509-nist-lpj1
until [ "$(date -u +%Y%m%d)" -ge 20261126 ]; do sleep 300; done
sub vt509-nist-nbe25 "vt509-nist-nbe25: VT NB neighbour anchors w 0.25 (N-1c edges written) [GPU]"
sub vt509-nist-nbe50 "vt509-nist-nbe50: VT NB neighbour anchors w 0.5 (N-1c edges written) [GPU]"
sub vt509-nist-kmax15 "vt509-nist-kmax15: VT_RULE kmax 15 [GPU]"
waitk vt509-nist-lpg1
sub vt509-nist-lpg1 "vt509-nist-lpg1: VT prior vt_lp_g1 [GPU]"
waitk vt509-nist-lpj1
sub vt509-nist-lpj1 "vt509-nist-lpj1: VT prior vt_lp_j1 [GPU]"
echo "$(date -u) chain done"
