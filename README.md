# CASMI26: finding molecules from their mass spectra

This is the full working folder of one team (Kaggle account `ditygr`) in the Kaggle competition
**Enveda CASMI26: Molecule ID from Mass Spectra** (2026-10-01 to 2026-12-14).

An AI agent (Claude Code) did the work. One human guided it. Free and cheap helper
agents (DeepSeek, Kimi, GLM and other models through opencode, plus OpenAI Codex) did a lot of the side analysis.
Everything is here: the code, the notebooks, the prompts sent to the helpers, their reports,
every submission with its score, and a long reflection on what went wrong.

## The result

| | Score | Note |
|---|---|---|
| Best public score | **0.543** | rank 99 of 7,425 teams on the public board |
| Final private score | **0.373** | from the 2 notebooks we picked (`p531wcap`, `p531rbu`) |
| Best private score we ever made | **0.379** | 3 times: Oct 15–16 (our own GLACIER fine-tune) and one Dec 12 run |
| Public leader | 0.595 public | fell to rank 253 on private (0.386) |
| Private winner (unverified) | 0.509 private | MarvinTMB, rank 2,453 on the public board (0.529); no hand rules, own models |
| Places 2 / 3 / 4 / 6 | 0.486 / 0.473 / 0.465 / 0.455 | all trusted their own validation over the board; all had a structure generator. See [REFLECTION section 14](docs/REFLECTION.md) |
| Official private rank | *to be added* | |

![Public score climbed +0.124 while private moved +0.016](docs/public_vs_private.png)

**The one-line lesson:** we pushed the public score up by +0.124, but the private score only moved +0.016.
The public board had about 125 molecules. Most of our "wins" on it were noise or overfitting to those 125.
Our best private score came in mid-October, from our own model, before we switched to copying public notebooks.

Read [docs/REFLECTION.md](docs/REFLECTION.md) for the full story.

## The task

You get an MS/MS spectrum: a list of fragment masses and their sizes, from one unknown molecule.
You must return a ranked list of 25 candidate structures. The score is MRR@25 on the first 14 characters of
the InChIKey (the 2D structure). Rank 1 right = 1.0, rank 2 = 0.5, and so on; missing = 0.

The hidden test had 400 molecules. About 125 were scored on the public board, and about 275 on the private board.
That small public set is the root of most of our mistakes.

## How the final pipeline works

The last notebooks (`kaggle/p531*`) are a public notebook stack plus our own changes:

1. **Find the formula and adduct** from the precursor mass and isotope pattern.
2. **Get candidates** with the same mass: COCONUT natural products, PubChem, and a big set of virtual
   natural products (one-step changes to known ones).
3. **Library match:** compare the spectrum with real reference spectra (MassBank, MSnLib, GNPS and others).
   A strong match locks rank 1.
4. **Score the rest** with an ensemble of neural spectrum-to-structure models and spectrum simulators
   (GLACIER, ICEBERG), and a LightGBM isomer re-ranker.
5. **Fuse** all scores into one list, with natural-product and formula-consensus priors.
6. **Our part (last 2 weeks):** rules that swap rank 1 and rank 2 when every neural model prefers rank 2
   (`r2w`, `wcap`), and tail re-ordering for ranks 2–25.

The October pipeline (`kaggle/nb_src/v29`–`v34`, `kaggle/v5*`, `kaggle/glacier_ft*`) was our own build on an early public recipe,
with GLACIER fine-tuned on Enveda timsTOF spectra.

## Timeline in 3 phases

| Phase | Dates | Submissions | Best public | Best private | What we did |
|---|---|---|---|---|---|
| 1. Own pipeline | Oct 3 – Oct 21 | ~90 | 0.453 | **0.379** | Forked a public recipe; knob search; fine-tuned GLACIER on Enveda timsTOF spectra; ensembles |
| 2. Copy chain | Oct 22 – Nov 30 | ~85 | 0.511 | 0.369 | Switched to newer public notebooks each time one beat us; added our parts on top; many one-knob probes |
| 3. Gold hunt | Dec 1 – Dec 14 | 55 | **0.543** | **0.379** | Copied the 0.521 and 0.531 public stacks; rank-1/rank-2 swap rules; helper-agent research fleet |

Full list: [docs/RESULTS.md](docs/RESULTS.md) and [docs/submissions.csv](docs/submissions.csv) (233 submissions, 229 scored).

## Numbers

| What | Count |
|---|---|
| Submissions | 233 (229 scored) |
| Kaggle notebooks built (folders with `kernel-metadata.json`) | 590, of which 88 are CPU twins |
| Prompts sent to helper agents | 172 task files + 7 briefs + 5 chat prompts ([index](docs/PROMPTS_INDEX.md)) |
| Helper reports | 361 in `analysis/deepseek/`; 116 have a clear verdict: 25 GO, 3 MAYBE, 88 NO-GO |
| Git commits (private history) | 203 |
| Messages from the human | 408 (from Oct 25 on) |

## Where to look

| Folder | What is in it |
|---|---|
| [docs/REFLECTION.md](docs/REFLECTION.md) | What went wrong, why, what I would do next time |
| [docs/JUDGE_RETRO.md](docs/JUDGE_RETRO.md) | After the comp: on 159 paired tests, did the public board or our offline benches predict private? |
| [docs/HELPERS.md](docs/HELPERS.md) | How the opencode and Codex helper agents did, and how to run them better |
| [docs/FEEDBACK.md](docs/FEEDBACK.md) | What the human told the agent, grouped by theme |
| [docs/RESULTS.md](docs/RESULTS.md) | Every submission with public and private scores |
| [docs/PROMPTS_INDEX.md](docs/PROMPTS_INDEX.md) | Every helper prompt, linked to its report and verdict |
| [docs/logs/](docs/logs/) | The working logs: `HANDOFF.md` (the agent's running notebook), `EXPERIMENTS.md`, morning reports |
| `kaggle/` | Every notebook pushed to Kaggle (one folder each) and the tools to build, push and submit them |
| `analysis/` | Offline benches and analyses. `analysis/deepseek/` = helper tasks and reports; `analysis/outside/` = Codex tasks |
| `research/` | Literature and web research notes, per round |
| `skills/` | 5 reusable Claude Code skills distilled from this project (see below) |
| `.claude/` | Project skill `kaggle-probe`, the `board-skeptic` agent, a hook that checks kernel metadata |

## Skills made from this project

These are for the next competition. Copy them to `~/.claude/skills/`. Start with `kaggle-comp-playbook`.

| Skill | Use it for |
|---|---|
| [skills/kaggle-comp-playbook](skills/kaggle-comp-playbook/SKILL.md) | **Start here.** Day-1-to-final-pick plan with hard gates, and [MISTAKES.md](skills/kaggle-comp-playbook/MISTAKES.md): 24 mistakes from this project, each with its evidence and the rule that blocks it |
| [skills/leaderboard-science](skills/leaderboard-science/SKILL.md) | How much a board move means; noise sizes; how to pick final submissions. Scripts: `lb_noise.py`, `board_log.py` (labels every board move TIE / WEAK / SIGNAL) |
| [skills/ml-comp-research](skills/ml-comp-research/SKILL.md) | Research and ideas: a research sweep (past winners first), error anatomy, a weekly idea portfolio, a size gate, pricing, an idea ledger. Scripts: `idea_size.py` (is the idea big enough to see?), `price_idea.py`. Has the CASMI casebook and BirdCLEF 2026 top-5 lessons |
| [skills/kaggle-code-comp-ops](skills/kaggle-code-comp-ops/SKILL.md) | Build a probe notebook, check it, make a CPU twin, push, babysit the queue, submit. Scripts: `probe.py`, `cpu_twin.py`, `babysit.sh`, `subs.py` |
| [skills/helper-agent-fleet](skills/helper-agent-fleet/SKILL.md) | Run cheap helper agents with task files, path checks and verdict rules. Script: `fleet.sh` |

## Build and push one probe

    python skills/kaggle-code-comp-ops/scripts/probe.py build kaggle/p531wcap p531xx --cell 41 --old "A" --new "B"
    PYTHONUTF8=1 kaggle kernels push -p kaggle/p531xx
    bash kaggle/tools/wait_submit.sh p531xx "message" 1

Older October flow: `python kaggle/tools/make_exp.py <name> --base v34 --push KEY=VALUE`.

## What is not here

- Competition data, downloaded libraries and model weights (licence and size). Paths in the code point to
  `data/`, `ext/` and `work/`, which are not in the repo.
- API tokens and keys.
- Large run outputs (`*.json`, `*.csv`, logs) under `analysis/` and `research/`.
- The old git history. This repo starts from one clean commit.

## Credits

Most of the final score came from public Kaggle notebooks. Thank you to their authors, among them
wangpenghua (the v29 fusion notebook we started from, itself built on work by Ahmed Berat Ozer, Seyit Kaan Gunes,
prvsiyan, megayak, Dmitrii Gluzdov and the ms-pred ICEBERG/GLACIER authors), amrkhalid124 (upstream-data 0.464), kozykappa (isomer fusion 0.521), ishankarnick (virtual natural products),
sanpier (the 0.531 neural rank-1 swap stack and the held-out scorer model), bgunshui (the 0.480 neural ensemble), and the authors of the neural ensembles and
GLACIER / ICEBERG ports we built on. Our own parts are marked in the notebook cells and in `docs/logs/HANDOFF.md`.
