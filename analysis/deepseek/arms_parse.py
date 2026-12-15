import re, io, json

TXT = r"analysis/deepseek/work/p514_arms.md"
lines = open(TXT, encoding="utf-8").read().splitlines()

arms, base, base_ref, base_score = [], None, None, None
in_arms = False
for ln in lines:
    if ln.startswith("### Arms on one base"):
        in_arms = True
        continue
    if ln.startswith("### Left out"):
        in_arms = False
        continue
    if not in_arms:
        continue
    m = re.match(r"####\s+(.*)", ln)
    if m:
        base = m.group(1).strip()
        continue
    m = re.match(r"Base: ref (\d+), score ([0-9.]+)\.?", ln)
    if m:
        base_ref, base_score = m.group(1), float(m.group(2).rstrip("."))
        continue
    if ln.startswith("| ref |") or ln.startswith("|---") or ln.startswith("| NA |"):
        continue
    m = re.match(r"\|\s*(\d+)\s*\|\s*([0-9-]+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*([0-9.]+)\s*\|\s*([+-][0-9.]+)\s*\|", ln)
    if m:
        ref, date, knob, value, score, delta = m.groups()
        arms.append(dict(base=base, base_ref=base_ref, base_score=base_score, ref=ref,
                         date=date, knob=knob, value=value, score=float(score), delta=delta))

print("arms parsed:", len(arms))
print("bases:", len({a['base'] for a in arms}))
pos = [a for a in arms if a['delta'].startswith('+')]
neg = [a for a in arms if a['delta'].startswith('-')]
zero = [a for a in arms if a['delta'] in ('+0.000', '-0.000', '0.000')]
gain2 = [a for a in arms if a['delta'].startswith('+') and float(a['delta']) > 0.002]
rose = [a for a in arms if a['delta'].startswith('+') and float(a['delta']) > 0]
print("pos", len(pos), "neg", len(neg), "zero", len(zero), "rose", len(rose), "gain>0.002", len(gain2))
print("\ntop gains:")
for a in sorted(arms, key=lambda x: -float(x['delta']))[:12]:
    print(f"  {a['delta']:>6} {a['ref']:>8} base {a['base_score']}  {a['knob']} = {a['value']}")
print("\nzero-delta arms:")
for a in zero:
    print(f"  {a['ref']:>8} base {a['base_score']}  {a['knob']} = {a['value']}  | {a['base'][:40]}")
