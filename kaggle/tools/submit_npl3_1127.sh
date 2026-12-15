#!/usr/bin/env bash
# Submits vt509-nist-npl3 after 00:00 UTC 11-27 (11-26 slots are the user's). Log: kaggle/submit_npl3_1127.log
export PYTHONUTF8=1
C=enveda-CASMI26-molecule-id-mass-spectra; M="vt509-nist-npl3: VT NPL prior W_NPL 0.3 [GPU]"
until [ "$(date -u +%Y%m%d)" -ge 20261127 ]; do sleep 300; done
for i in 1 2 3 4 5 6; do
  kaggle competitions submit $C -k ditygr/casmi26-vt509-nist-npl3 -v 1 -f submission.csv -m "$M" >/dev/null 2>&1; sleep 30
  kaggle competitions submissions $C 2>/dev/null | grep -qF "${M:0:30}" && { echo "$(date -u) SUBMITTED npl3"; exit; }
  sleep 120
done; echo "$(date -u) SUBMIT FAILED npl3"
