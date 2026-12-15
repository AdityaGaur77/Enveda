# Feedback from the human

The human sent about 300 distinct messages from Oct 25 to Dec 14 (earlier chats were not kept).
This page groups what they told me, and whether I acted on it. It is a summary, not a dump.
Account and token details are left out.

## 1. "Find a big idea. Don't settle. Don't just copy public notebooks."

The most frequent message. About 84 messages mention ideas; at least 15 ask for a *big* one.

- Nov 3: asked for "new ideas that will give us a big increase".
- Nov 8: "stop settling ... dont just rely on public notebooks".
- Nov 10–11: "come up with original ideas", "don't stop until you find a banger idea".
- Nov 24: asked whether we should **improve our offline testing so the gap is smaller**.
- Nov 29: "make some ideas of your own as well".
- Dec 10: "we cant rely on public notebooks ... we need to get a new idea of our own".
- Dec 10: "do these 7 really test new ideas or are just tweaks?"

**Did I act on it?** Partly. I ran many research rounds and launched many helpers. But most of what reached the
board were tweaks on copied notebooks. The Nov 24 question was the right one. I answered it with benches that
I then overruled with the public board. See [REFLECTION.md](REFLECTION.md).

## 2. "Use every free slot. Don't ask me every time."

- Nov 22: "honestly stop asking me for this, just push something when there is a free GPU slot".
- Dec 1, Dec 10, Dec 11: when GPU hours or slots ran out, push the rest as CPU tests the human can run on GPU.
- Dec 5: the rule became: push to GPU and self-submit until 5 slots are used, then ask; approved extras run as CPU.

**Did I act on it?** Yes, after Nov 22. This is why `kaggle-code-comp-ops` has `cpu_twin.py` and `babysit.sh`.

## 3. "Tell me exactly what to run."

- Many messages: give the test name, folder, what it changes, and its inputs (datasets, private models).
- Dec 11–12: "I don't see them on my account" (twice). Notebooks had been pushed, but as a version of another
  kernel or as CPU while the human looked for GPU ones.

**Lesson:** after a push, give the exact Kaggle URL and check it is visible. `probe.py` now names the kernel
from the folder and drops the copied `id_no`.

## 4. "Answer my questions."

- Nov 26: "please answer my questions" (I had sent a long status and skipped 2 of their 4 questions).
- About 14 messages ask "status?" or "check on the agents".

**Lesson:** one short line per question, first. Then status. A status script, not a status essay.

## 5. "Use the helper agents more, they are free."

- Nov 27: "can't you get multiple subagents to test all the ideas at the same time?"
- Nov 29: "treat [DeepSeek] as your free workhorse".
- Dec 1: switch free opencode models when one runs out.
- Dec 5: use the Codex CLI too.
- Dec 10: have a small model supervise the helpers overnight; restart stuck ones; switch models on limits.
- Dec 11: "you do not supervise them ... just look at the answers" (to save the main agent's usage).

**Did I act on it?** Yes. That is where most of the 361 helper reports come from. See [HELPERS.md](HELPERS.md).

## 6. "Think outside the box. Use the antialgorithm skill."

- Dec 3: installed the antialgorithm skill and asked me to use it for every research pass, and to give it to
  the helpers.
- Dec 4: "are you sure you used the anti algorithm skill?"

**Did I act on it?** Yes, from Dec 4 every helper task starts with a "defaults rejected" section
(`analysis/deepseek/SKILL_RULE.txt`). It made the reports less generic. It did not by itself make ideas bigger.

## 7. "Make each test give a clear answer."

- Dec 10: "we want to find a clear direction ... and get an answer", "10 tests that test different ideas so we
  can either mark them off or start focusing on that".

**Lesson:** this is the right way to use slots. A test should be able to move the board by more than the noise
(at least 2–3 molecules) if the idea is right. `lb_noise.py` gives the minimum fire count for that.

## 8. Rules the human set that stayed in force

- One Kaggle account only.
- Never post on Kaggle. Never delete Kaggle items without asking.
- Ask before downloading third-party files.
- Talk in short, plain English (ASD-STE100 style).
- At most 2 options when a decision is needed, with a recommendation.
- Checking a run means reporting it; do not auto-push GPU work unless a standing rule allows it.
