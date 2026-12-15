from pathlib import Path
for name in ["an_self", "an_self2", "an_origin", "an_var", "an_neg", "an_reverse", "an_ret", "an_slots", "an_frag", "an_pool", "an_xadd", "an_gen"]:
    p = Path("analysis/deepseek") / f"{name}.md"
    print("=" * 25, name)
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()[:9]:
        print(ln)
    print()
