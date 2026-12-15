"""What the hedge identity collisions are worth: MRR before vs after compacting duplicates."""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
rows = [r for r in d["rows"] if r.get("status") == "ok"]


def rr(rank):
    return 1.0 / rank if rank and 1 <= rank <= 25 else 0.0


cur = rep = 0.0
changed = improved = worsened = 0
examples = []
n_col = 0
for r in rows:
    ids = list(r["ids25"])
    truth = r["truth_id"]
    if truth is None:
        continue
    cur_r = r["truth_rank"] or 0
    seen, dedup = set(), []
    for x in ids:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    n_dup = len(ids) - len(dedup)
    if n_dup:
        n_col += 1
    rep_r = dedup.index(truth) + 1 if truth in dedup else 0
    cur += rr(cur_r)
    rep += rr(rep_r)
    if rep_r != cur_r:
        changed += 1
        improved += rep_r < cur_r
        worsened += rep_r > cur_r
        if len(examples) < 8:
            examples.append(dict(mid=r["key"], before=cur_r, after=rep_r, dup_slots=n_dup))

n = len([r for r in rows if r["truth_id"] is not None and r["truth_rank"]])
out = dict(n_ok=len(rows), n_with_truth_rank=n, lists_with_duplicate_ids=n_col,
           mrr_before=cur / n, mrr_after_compact=rep / n, delta=(rep - cur) / n,
           changed=changed, improved=improved, worsened=worsened, examples=examples)
print(json.dumps(out, indent=1))
(W / "an_key_hedge_ceiling.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
