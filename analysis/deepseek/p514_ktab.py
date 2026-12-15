"""Tabulate the specific knobs the p514 notebooks disagree on."""
import re
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\p514\work")
NAMES = ["OURS",
         "casmi26-0-514-exp355-ice-gl-guarded-h1n1",
         "casmi26-0-514-what-moved-the-board-78-arms",
         "casmi26-exp365-parent512-icegl065-r1lock",
         "casmi26-exp367-0514-top40-lam06",
         "casmi26-exp369-0514-nlcr1-gl065",
         "casmi-e120-verbatim-aditya-0514-icegl"]

PATTERNS = [
    ("VT_CFG", re.compile(r"^_VT_CFG\s*=|'W_LP'")),
    ("NPX_LAM", re.compile(r"^NPX_LAM|_NPX_LAM\s*=|^NPX_")),
    ("NLC", re.compile(r"^NLC_[A-Z_]+\s*=|^ENABLE_NLC|^NLC\s*=")),
    ("RERANK_CALL", re.compile(r"_order\s*=\s*_gl_fuse\.rerank_multi")),
    ("ICEGL_POLICY", re.compile(r"^ICEGL_GL_POLICY\s*=")),
    ("EXTLIB_TAU", re.compile(r"^EXTLIB_TAU\s*=")),
    ("TIER2", re.compile(r"^EXTLIB_TIER2_TAU\s*=")),
    ("PRESET", re.compile(r"^V8\s*=|^VARIANT\s*=")),
    ("FUSION_BUDGET", re.compile(r"budget_s=\d+")),
    ("TOPK_CAND", re.compile(r"_cands\[:\d+\]")),
    ("ICECANDS_TOPN", re.compile(r"ice_candidates\(_top25, _fms, top_n=\d+\)")),
]


def main():
    for label, pat in PATTERNS:
        print("=" * 100)
        print(label)
        for n in NAMES:
            d = W / n
            hits = []
            for f in sorted(d.glob("c*.py")):
                for ln in f.read_text(encoding="utf-8").splitlines():
                    st = ln.strip()
                    if not st or st.startswith("#"):
                        continue
                    if pat.search(st):
                        hits.append(f"{f.stem}: {st[:120]}")
            if not hits:
                print(f"  {n:52s} -")
            for h in dict.fromkeys(hits):
                print(f"  {n:52s} {h}")


if __name__ == "__main__":
    main()
