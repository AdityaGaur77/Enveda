---
name: kaggle-probe
description: Build one CASMI26 board probe from a base notebook dir (e.g. kaggle/p531s or kaggle/p531dp4), change one constant or cell, push it to Kaggle GPU and start the gated auto-submit. Use when a test is ready for the leaderboard.
---
# kaggle-probe

One probe = one question. Change ONE thing from a base that has a known LB score.

1. Copy: `cp -r kaggle/<base> kaggle/<new>`; rename the .ipynb to `casmi26-<new>.ipynb`.
2. Edit the cell in Python (json load/dump, `ensure_ascii=False, indent=1`); `compile()` the changed cell source.
3. kernel-metadata.json: set `id` = `ditygr/casmi26-<new>`, `title`, `code_file`; DELETE `id_no`
   (a copied id_no gives 403). Every file a new cell reads must be in `dataset_sources`.
4. Notebook must stay < ~1 MB (bare "400 Bad Request" on push = too big).
5. Push: `PYTHONUTF8=1 kaggle kernels push -p kaggle/<new>`.
6. Gated submit (only for notebooks that write dp_audit.json):
   `powershell -c "Start-Process -WindowStyle Hidden -FilePath 'C:\Program Files\Git\bin\bash.exe' -ArgumentList '/c/Users/adity/Downloads/Enveda/kaggle/tools/submit_gated.sh','<new>','<ver>','\"<msg>\"' -RedirectStandardOutput C:\Users\adity\Downloads\Enveda\work\agentlogs\submit_<new>.log"`
   Other notebooks: `bash kaggle/tools/wait_submit.sh <new> "<msg>" <ver>` in the background.
7. 5 submissions per UTC day. Check `kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra --csv` first.
8. Write one line in the HANDOFF.md top block: name, the one change, the question it answers.
