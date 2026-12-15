@echo off
set PYTHONUTF8=1
set C=enveda-CASMI26-molecule-id-mass-spectra
cd /d C:\Users\adity\Downloads\Enveda
kaggle competitions submit %C% -k ditygr/casmi26-vt509-nist-lookup -v 1 -f submission.csv -m "p28lookup rank1 = duplicate-row annotation: is the train label the compound or a relabelled decoy PROBE"
