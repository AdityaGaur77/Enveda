import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_key_evidence.json").read_text(encoding="utf-8"))
for name, s in d["summary"].items():
    for arm in ("sum", "lse"):
        a = s["arms"][arm]
        rows = [t for t in a["transition_examples"] if t["kind"] in ("win", "loss")]
        print(name, arm, "top1 W/L", a["top1_wins"], a["top1_losses"])
        for t in rows:
            print("   ", t["kind"], t["mid"], "rank", t["old_rank"], "->", t["new_rank"],
                  "truth_group", t["truth_group_size"], "old_top_group", t["old_top_group_size"],
                  "new_top_group", t["new_top_group_size"])
