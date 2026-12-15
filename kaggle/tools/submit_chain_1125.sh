#!/usr/bin/env bash
# 2026-11-25 submit chain (detached; log: kaggle/submit_chain_1125.log).
# Waits for vt509-nist-np3 and vt509-nist-post, submits each that COMPLETES, then pushes kz509 and submits it.
export PYTHONUTF8=1
C=enveda-CASMI26-molecule-id-mass-spectra
K=/c/Users/adity/Downloads/Enveda/kaggle
st() { kaggle kernels status ditygr/casmi26-$1 2>/dev/null | grep -o 'Status\.[A-Z_]*'; }
waitk() { sleep 120; until st $1 | grep -qE 'COMPLETE|ERROR|CANCEL'; do sleep 180; done; echo "$(date -u) $1 $(st $1)"; }
sub() {  # sub <slug> <message>; retries on network errors, confirms by message prefix
  st $1 | grep -q COMPLETE || { echo "$(date -u) SKIP $1 (not COMPLETE)"; return; }
  for i in 1 2 3 4 5 6; do
    kaggle competitions submit $C -k ditygr/casmi26-$1 -v 1 -f submission.csv -m "$2" >/dev/null 2>&1; sleep 30
    kaggle competitions submissions $C 2>/dev/null | grep -qF "${2:0:30}" && { echo "$(date -u) SUBMITTED $1"; return; }
    sleep 120
  done; echo "$(date -u) SUBMIT FAILED $1"
}
echo "$(date -u) chain start"
waitk vt509-nist-np3
sub vt509-nist-np3 "vt509-nist-np3: VT consensus W_NP 0.3 (n_parents prior on virtual candidates) [GPU]"
cd $K/kz509 && echo "$(date -u) push kz509: $(kaggle kernels push -p . 2>&1 | grep -v outdated | tail -1)"
waitk vt509-nist-post
sub vt509-nist-post "vt509-nist-post: NPX + E180X re-run after the VT tier [GPU]"
waitk kz509
sub kz509 "kz509: public kozykappa VT + NPF + c1 1.25 verbatim [GPU]"
echo "$(date -u) chain done"
