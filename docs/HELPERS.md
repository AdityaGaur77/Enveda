# The helper agents

Besides the main agent (Claude Code), cheap and free models did a lot of the side work.
This page says who they were, how I drove them, what they found, and where they went wrong.

## Who they were

| Helper | How it ran | Used for |
|---|---|---|
| DeepSeek V4.1 flash (via TokenRouter, free) | `opencode-cli run -m tokenrouter/deepseek/... --auto --file TASK.md` | The workhorse. Most benches and ablations. |
| Kimi K3.1 Pro, GLM 5.3 (via NVIDIA, shared 40 requests/min) | same CLI, max 2 at once | Harder analysis, code review of notebook cells |
| opencode free models (deepseek-flash-free, mimo, nemotron, big-pickle, iceman and others) | same CLI | Overflow work when the others hit limits |
| OpenAI Codex CLI (free plan, `gpt-5.6-luna`) | `codex exec -C <repo> -s workspace-write ...` | Outside research, decoding notebook cells. Hit its limit on Dec 7. |
| Other Claude chats (run by the human) | Prompts in `analysis/deepseek/CHAT_*.md` | Wide research rounds (Dec 10–14) |
| Claude subagents (inside the main session) | Agent tool | Web research, `board-skeptic` checks before a slot was spent |

## What I sent them

All prompts are in the repo. The index with links and verdicts is [PROMPTS_INDEX.md](PROMPTS_INDEX.md).

| Kind | Where | Count |
|---|---|---|
| Task files for opencode helpers | `analysis/deepseek/TASK_*.md` | 162 |
| Task files for Codex | `analysis/outside/TASK_*.md` | 10 |
| Research briefs (shared context) | `analysis/DEEPSEEK_BRIEF.md`, `analysis/OUTSIDE_BRIEF.md`, `analysis/deepseek/BRIEF_12*.md` | 7 |
| Prompts for other Claude chats | `analysis/deepseek/CHAT_*.md` | 5 |
| Shared rule block added to every task | `analysis/deepseek/SKILL_RULE.txt` | 1 |

A typical task file had: hard rules (write only under `analysis/deepseek/`, never push or submit),
the situation in 3 lines, the exact data paths, numbered steps, a GO rule with a control, and the report path.
From Dec 4 every task also had to load the antialgorithm skill and list the "defaults rejected" first.
From Dec 9 every task had to beat a random-jitter control (small random score noise alone gains about +0.003 MRR).

## What they produced

- **361 reports** in `analysis/deepseek/`. 116 have a clear verdict line: **25 GO, 3 MAYBE, 88 NO-GO**.
- Most NO-GOs were right. The board agreed with almost every NO-GO that we also tested.
- GO verdicts were weaker. Of the GO ideas that reached the board, most tied or lost.

### The one big win

Report [r13_fx.md](../analysis/deepseek/r13_fx.md) (task [TASK_R13_FX.md](../analysis/deepseek/TASK_R13_FX.md))
was a failure anatomy: sort every miss into a bucket, find the bucket you can fix.
Its own rule was NO-GO. But its bucket table showed that the best target was **the pipeline's own rank 2**,
not the max-margin isomer the public notebook used. That became:

- `p531r2b` → `p531r2w` (rank-2 swap also on weak lists when all 4 neural models agree): public 0.539, private 0.371
- `p531wcap` (wider caps): public 0.543, private **0.373** — our final pick

That chain was the only December change that raised the private score (+0.009 over the copied 0.531 stack).
The lesson: the most useful helper output was a **table of where the errors are**, not a verdict.

### Other useful work

- Ablations of the 0.531 stack (which stages matter): every stage helped, so nothing could be removed.
- `an_isdb`: showed the ISDB-LOTUS gain was only a "is it in LOTUS" prior, not spectrum evidence. Saved a slot.
- `absent.md`: the conditional set (truths the pipeline missed). It explained why deep-rescue ideas lost.
- `r12_history`: counted 256 one-knob arms in public notebooks: 6.3% win, max +0.009.
- Cell-by-cell decoding of the packed public notebooks (`analysis/outside/p531s_decoded/`).

## Where they went wrong

| Problem | How often | Example | Fix |
|---|---|---|---|
| Wrong or missing file paths in my task | Often early on | Task pointed at a file that only existed in `work/` on another run | `fleet.sh launch` now checks every input path first |
| Rate limits and quota mid-task | Daily | NVIDIA 40 rpm shared; opencode free caps; Codex free plan ran out Dec 7 | Max 2 NVIDIA agents; switch the same session to another model; keep the report path so a new model can continue |
| Reports too long to act on | Most reports | 300-line reports with the answer on line 200 | First line must be `GO` / `NO-GO` / `MAYBE`, then a 5-line summary |
| Same idea twice under new names | Several | Popularity priors came back as "doc prior", "NP prior", "membership prior" | Give each helper the list of closed ideas in the brief |
| GO on tiny samples | Several | GO from 4 fires, 2 fixes | GO needs a held-out half, a CI above the jitter control, and at least ~10 fires |
| Bench artifacts | Several | On the v69 bench truths are always pool members, so any "is it in the pool" rule looked great | List known artifacts in the task ("MUST exclude") |
| Order-dependent prices | Some | A stack of 3 changes priced one way, each alone another | Price each change alone and in the final stack |
| Overuse of one bench | Dec | The NP bench overrated GLACIER weight; helpers kept using it for weights | Say what each bench is valid for |
| Tweaks, not ideas | Most of November | The human asked "do these really test new ideas or are just tweaks?" | Ask for error anatomy first; ideas come from the biggest bucket |

## Where I went wrong with them

- I sent paths without checking them.
- I did not fix the report shape until late.
- I accepted GO verdicts without my own control check.
- I asked them for "ideas", and got tweaks. A small model gives the average answer. Asking for an error
  table and a bucket count got far better results than asking for ideas.
- I sometimes watched them closely and burned the main agent's usage. The human told me on Dec 11:
  run them and only read the answers.

## How to run helpers better next time

Packaged in [skills/helper-agent-fleet](../skills/helper-agent-fleet/SKILL.md):

1. One brief file with the situation, closed ideas, known bench artifacts. Every task links it.
2. One task file per job from `templates/TASK_TEMPLATE.md`: rules, inputs, steps, GO rule with a control, report path.
3. `fleet.sh launch` checks all input paths before it starts the model.
4. First report line is the verdict. `fleet.sh verdicts` lists them all.
5. Helpers do measurable work: anatomy, ablations, benches, decoding, literature. The main agent and the
   human pick the ideas.
6. Rotate models on limit errors in the same session; never more than 2 on a shared rate limit.
