import re

TXT = r"analysis/deepseek/work/p514_arms.md"
lines = open(TXT, encoding="utf-8").read().splitlines()
arms, base, base_ref, base_score, in_arms = [], None, None, None, False
for ln in lines:
    if ln.startswith("### Arms on one base"):
        in_arms = True; continue
    if ln.startswith("### Left out"):
        in_arms = False; continue
    if not in_arms:
        continue
    m = re.match(r"####\s+(.*)", ln)
    if m:
        base = m.group(1).strip(); continue
    m = re.match(r"Base: ref (\d+), score ([0-9.]+)\.?", ln)
    if m:
        base_ref, base_score = m.group(1), float(m.group(2).rstrip(".")); continue
    if ln.startswith("| ref |") or ln.startswith("|---"):
        continue
    m = re.match(r"\|\s*(\d+)\s*\|\s*([0-9-]+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*([0-9.]+)\s*\|\s*([+-][0-9.]+)\s*\|", ln)
    if m and not base.startswith("Unclear"):
        ref, date, knob, value, score, delta = m.groups()
        arms.append(dict(base=base, base_ref=base_ref, base_score=base_score, ref=ref,
                         date=date, knob=knob, value=value, score=float(score), delta=delta))

print("arms (excl Unclear):", len(arms))
for i, a in enumerate(arms, 1):
    print(f"{i:2d}. {a['delta']:>6} {a['ref']} b{a['base_score']} | {a['knob']} = {a['value']} | {a['base']}")
