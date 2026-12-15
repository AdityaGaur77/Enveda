import sys
from pathlib import Path

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
from analog_variants import merged_rank

base = [f"k{i}" for i in range(1, 26)]
new = ["n1", "n2", "n3", "n4", "n5"]
r = merged_rank(base, new, (2, 4, 6, 8, 10), "k3")
print("k3 at", r)
assert r == 5
assert merged_rank(base, new, (2, 4, 6, 8, 10), "n1") == 2
assert merged_rank(base, new, (2, 4, 6, 8, 10), "k1") == 1
r = merged_rank(base, new, (1, 2, 4, 6, 8), "k1")
print("k1 at", r)
assert r == 3
assert merged_rank(base, new, (1, 2, 4, 6, 8), "n1") == 1
assert merged_rank(base, new, (1, 2, 4, 6, 8), "n5") == 8
r = merged_rank(base, new, (2, 3, 4, 5, 6), "k2")
print("k2 at", r)
assert r == 7
# truth not inserted and not in base -> None
assert merged_rank(base[:5], new, (2, 4, 6, 8, 10), "zz") is None
print("merged_rank ok")
