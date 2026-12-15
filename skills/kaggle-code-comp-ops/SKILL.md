---
name: kaggle-code-comp-ops
description: Run the mechanics of a Kaggle code competition from the CLI - build one-change notebook probes, verify them, make CPU twins, push them, babysit queued runs and submit each output exactly once, and pull the full submission list with private scores. Use when building, pushing, checking or submitting Kaggle notebook kernels, when a run looks stuck or a submit watcher died, or when the user asks "status?" on a Kaggle competition.
---

# kaggle-code-comp-ops

Built from two months of CASMI26 (229 scored submissions, ~590 kernel dirs). Most lost slots and lost nights
came from mechanics, not ideas. This skill is the checklist and the scripts. Scripts live in `scripts/`
next to this file; run them with the repo root as the working directory.

## The loop for one test

1. **Build** from a base dir with a known board score, one change only:
   `python scripts/probe.py build <base_dir> <new_dir> --owner <user> --cell N --old "<text>" --new "<text>"`
   (several edits: `--edits edits.json` = `[[cell, old, new], ...]`). It refuses to overwrite an existing dir -
   pick a slug that is new on Kaggle too (`kaggle kernels status <user>/<slug>` must say "not found"; a reused
   slug pushes a new version of an OLD kernel and your watcher then submits the old version).
2. **Verify**: `python scripts/probe.py verify <base_dir> <new_dir> --owner <user>`. Read the "changed cells"
   line: it must list only the cells you meant. Zero PROBLEM lines before any push.
3. **If the new code reads a file**, check that file's dataset is in `dataset_sources`. A missing input
   makes a guarded cell skip silently and the run ties the base exactly - a tie that looks like a result.
4. **Push**: `PYTHONUTF8=1 kaggle kernels push -p <new_dir>`. Limits: 2 GPU + 5 CPU batch sessions at once,
   ~1 MB notebook (bare "400 Bad Request" = too big), 5 submissions per UTC day.
5. **Watch and submit once**: write a plan file and run `scripts/babysit.sh` detached
   (`COMP=<comp> OWNER=<user> nohup bash scripts/babysit.sh plan.txt > babysit.log 2>&1 &`).
   Line format `<dir>|<message>|new` or `<dir>|<message>|<version>` for runs the user started by hand.
6. **Log** one line per test where the project keeps state (HANDOFF/README): name, the one change, the question.

## CPU twins

`python scripts/cpu_twin.py <dir>` -> `<dir>-cpu` (enable_gpu false, a first cell that fakes `nvidia-smi` only
when none exists). Use it when GPU sessions are full and the user will switch the run to GPU on the website.
Every cell index is +1 in the twin. Verify a twin against `<base>-cpu`, not the GPU base. Pipelines with time
budgets may not finish on CPU - check one twin end to end first.

## Status in one command

`python scripts/subs.py <comp> --out subs.csv` pulls every page (the CLI's page_number is ignored; only the
API's next_page_token works) and prints today's count, best public and, after the deadline, best private.
Answer "status?" with: what is running (`kaggle kernels status`), what was submitted today, what is pending,
what is next. Keep it to a short table.

## Gotchas that each cost a real run

- Pulled public notebooks carry the author's `id_no`: push gives 403. `probe.py` drops it.
- A forked notebook may pin `gcr.io/kaggle-images/...` (a CPU image): `enable_gpu` is then ignored and the run
  is silently CPU. Check the commit log for "cuda" before submitting.
- The default GPU image can change Python version and break pinned wheels; pin a working GPU image.
- A code-competition submission reruns the notebook in the committed environment; a CPU commit = CPU scoring.
- `kaggle kernels output` bulk downloads can get the account rate-limited (429) for hours; use `--file-pattern`.
- Status polling must match `KernelWorkerStatus.<STATE>` exactly. A network traceback contains "Error".
- A hand re-run creates version N+1. Submit the version that actually ran.
- A run can sit in QUEUED for hours near a deadline. The CLI cannot cancel it; the website can.
- Windows: `PYTHONUTF8=1` for push; Git Bash, not WSL bash, for detached scripts; a background job dies with
  the chat in some setups - re-check watchers at every session start.
- Never copy a dir onto an existing path; never `rmtree` a dir you did not create this session.

## Rules to keep

One Kaggle account per person (rules forbid multiple accounts; a team merge is the legal way to pool slots).
Never post in the forum or delete Kaggle items without the user's explicit OK. Never save a pasted API token
to disk or reuse it; tell the user to rotate a token that was pasted in chat.
