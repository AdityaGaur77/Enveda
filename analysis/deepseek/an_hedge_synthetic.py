"""Smoke-test an_hedge_eval.apply_arm / arm ranking on synthetic molecules."""
import sys
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import an_hedge_eval as E

# synthetic molecule: ids A..J, tans to r1 (id A): r2 near-copy, others spread
ids = list("ABCDEFGHIJ")
kinds = ["base", "new", "base", "new", "base", "new", "base", "new", "base", "new"]
tans = {(0, 1): 0.90, (0, 2): 0.30, (0, 3): 0.20, (0, 4): 0.25, (0, 5): 0.80,
        (0, 6): 0.10, (0, 7): 0.15, (0, 8): 0.20, (0, 9): 0.30}
m = dict(key="x", ids=ids, kinds=kinds, tans=tans, truth_id="C", truth=3, n_new=5,
         half="fit", tan12=0.90)

o = E.apply_arm(m, "h2first", 0.85, 0.5)
assert o == [0, 2, 1, 3, 4, 5, 6, 7, 8, 9], o  # C (idx2) promoted to rank 2
pos = o.index(ids.index("C")) + 1
assert pos == 2, pos

o = E.apply_arm(m, "h2first3", 0.85, 0.5)
# first diff = idx2 (C) -> rank2; next diff among remaining = idx3 (D, 0.20) -> rank3
assert o[:4] == [0, 2, 3, 1], o

o = E.apply_arm(m, "h2swap", 0.85, 0.5)
assert o[:3] == [0, 2, 1] and o[3] == 3, o

o = E.apply_arm(m, "h2analog", 0.85, 0.5)
# analog slots 3,5,7,9: tan 0.20, 0.80, 0.15, 0.30 -> first diff = idx3 -> rank 2
assert o[:3] == [0, 3, 1], o

m2 = dict(m, truth_id="D")
o = E.apply_arm(m2, "g25", 0.85, 0.5)
# ranks2-5 = idx1(0.90 copy),2(0.30),3(0.20),4(0.25): diff = 2,3,4; copies = 1
assert o == [0, 2, 3, 4, 1, 5, 6, 7, 8, 9], o

# gate not firing
assert E.apply_arm(m, "h2first", 0.95, 0.5) is None
# no analog slots (kinds base)
m3 = dict(m, kinds=["base"] * 10)
assert E.apply_arm(m3, "h2analog", 0.85, 0.5) is None
# no different candidate in 3-10
m4 = dict(m, tans={**tans, (0, 2): 0.9, (0, 3): 0.9, (0, 4): 0.9, (0, 5): 0.9,
                   (0, 6): 0.9, (0, 7): 0.9, (0, 8): 0.9, (0, 9): 0.9})
assert E.apply_arm(m4, "h2first", 0.85, 0.5) is None
assert E.apply_arm(m4, "g25", 0.85, 0.5) is None

# rank-1 lock check on every arm
for name in E.ARMS:
    o = E.apply_arm(m, name, 0.85, 0.5)
    if o:
        assert o[0] == 0, (name, o)

# truth rank under h2first when truth is the demoted r2
m5 = dict(m, truth_id="B")
o = E.apply_arm(m5, "h2first", 0.85, 0.5)
assert o.index(1) + 1 == 3, o  # B demoted from rank 2 to 3
print("all arm tests passed")
