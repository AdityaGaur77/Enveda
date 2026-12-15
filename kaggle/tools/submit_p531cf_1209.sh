#!/bin/bash
cd /c/Users/adity/Downloads/Enveda
until [ "$(date -u +%Y%m%d)" -ge 20261209 ]; do sleep 600; done
bash kaggle/tools/wait_submit.sh p531cf "p531cf [GPU]: p531s, neural swap arm a cap ordered by leader softmax confidence" 1
