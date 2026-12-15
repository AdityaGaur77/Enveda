---
name: helper-agent-fleet
description: Run cheap helper agents (opencode CLI with DeepSeek / NVIDIA / free models, Codex CLI, other Claude chats) as a research and analysis fleet from a main Claude session - write the brief and task files, check their paths, launch, watch rate limits, restart or switch models, and triage reports. Use when the user asks to "start the opencode agents", "give the agents work", "check on the agents", or wants research parallelized across free models or other chats.
---

# helper-agent-fleet

From CASMI26: ~170 task files, ~360 reports, 5 Claude research chats, 10 Codex tasks over two weeks. One helper
idea became our only December private-score gain (a 4-of-4 model-agreement swap, report `r13_fx`). Most of
the rest were careful NO-GOs: useful for closing doors, but slow and costly to supervise.

## Roles

- **Main session (you):** owns the brief, the bench, the decisions, every push and submit. Helpers never push,
  submit, post, download or edit the shipped code.
- **Helpers:** measure one question on the shared bench and write one report. Good at: pricing a rule,
  auditing a notebook, enumerating a cell's thresholds, error tables. Weak at: genuinely new ideas, judging
  whether a bench mirrors the hidden set, knowing when to stop.

## Setup per round

1. Write/refresh the brief from `templates/BRIEF_TEMPLATE.md`: goal, base, bench and its biases, flip size,
   tested list, no-go list. Append UPDATE lines; never rewrite history.
2. One task file per question from `templates/TASK_TEMPLATE.md`. Name real paths relative to the work dir.
3. Launch with `bash scripts/fleet.sh launch <TITLE> <model> <task.md>`. It refuses to start when a path named
   in the task does not exist - the most common waste (an agent spends its first hour searching).
4. Check with `bash scripts/fleet.sh status` (alive, rate-limit hits, last line). Do not poll in a loop; check
   when the user asks or at natural breaks.
5. Triage: `bash scripts/fleet.sh verdicts <report dir>`; read only GO/MAYBE reports fully; give every GO to a
   skeptic pass (see `ml-comp-research/references/validation-and-pricing.md`) before building anything.

## Models and limits (as of Dec 2026, user's setup)

- opencode CLI: `opencode-cli --standalone run -m <model> --title <T> --auto --file <task.md> "<msg>"`;
  continue a session: `run -s <session-id> -m <model> "<msg>"`; `session list` shows titles.
- NVIDIA keys share one ~40 requests/min limit: at most 2 NVIDIA agents at once. Queue errors
  ("max_wait_ms", HTTP 429) end the run - relaunch on another model.
- Free tokenrouter DeepSeek: slow but steady workhorse. Opencode free models have usage caps: when one runs
  out, continue the same session on another model. OpenRouter free tier was too slow.
- Codex CLI (free plan): only the model the plan allows; it works in a git worktree in the desktop app, so
  untracked files are missing there - use the CLI with `-C <repo>`.
- Background agents die when the PC sleeps or restarts; re-check at every session start.

## Failure modes seen, and the fix

| Failure | Fix |
|---|---|
| Wrong paths in the task file | `fleet.sh launch` path check |
| Reports of 300+ lines with the verdict buried | first-line verdict, 150-line cap, tables in side files |
| Same idea proposed again under a new name | tested + no-go list in the brief; reject on sight |
| Bench reused for 100+ ideas; a few pass by luck | ledger with a running count; sealed-half confirmation |
| Order-dependent bench prices (same rule +1.48 vs 0.00) | price on the order the real pipeline produces |
| GO at p = 0.0005 on 4 fires | demand expected hidden reach and public hits before building |
| The user copy-pastes prompts between Claude chats | write the prompt to a file the other chat reads, or use a relay/shared-notes skill if installed |
| Main session spends its budget babysitting | launch, then check only at breaks; a cheap watchdog agent may restart stuck helpers |

## What to ask helpers for (high value per token)

Error tables on validation, exact-text audits of a notebook cell, pricing a fully specified rule with controls,
enumerating thresholds/cuts, reproducing a public notebook's claim. Not "find a breakthrough" - give that to
one strong model with the error table in hand, and expect the honest answer to be "train a better model".

## Docs rot agents (CASMI26 winner)

Agents defer to documentation over code and "narrativize" from it. Keep shared docs to eval records and a short
status. In every task, point helpers at the code and the data, and ask them to cite the code line for each claim.
