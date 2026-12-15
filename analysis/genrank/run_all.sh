#!/bin/sh
# genrank pipeline after retrieve_k20.py: generate -> features -> evaluate (CPU only, offline)
cd /c/Users/adity/Downloads/Enveda
until grep -q "mols with a parent" work/genrank/retrieve_k20.log; do sleep 15; done
work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/genrank/gen.py --procs 14 > work/genrank/gen.log 2>&1 || exit 1
work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/genrank/feat.py --procs 14 > work/genrank/feat.log 2>&1 || exit 2
py -3.11 -I -X utf8 analysis/genrank/evaluate.py > work/genrank/evaluate.log 2>&1 || exit 3
echo ALL DONE
