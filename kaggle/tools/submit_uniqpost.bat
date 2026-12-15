@echo off
set PYTHONUTF8=1
set C=enveda-CASMI26-molecule-id-mass-spectra
cd /d C:\Users\adity\Downloads\Enveda
kaggle competitions submit %C% -k ditygr/casmi26-vt509-nist-uniqpost -v 1 -f submission.csv -m "vt509-nist-uniqpost UNIQ dedup rerun after VT inserts GPU"
