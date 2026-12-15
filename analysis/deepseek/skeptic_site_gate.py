# Gate-shift proxy on real VT output (12 visible molecules, p524 commit): add w*z (random within each PS sibling group) and
# count lists whose rank-1 gate result (new[0].s > tz1 + 1.5) changes. Random z = what SITE does on a present-truth list
# (truth is never a VT row there, so the z is uninformative).
import json, numpy as np, sys
R = json.load(open(sys.argv[1])); rng = np.random.default_rng(0)
for wmul in (1.0, 2.0):
    on = off = sw = 0; N = 2000
    for _ in range(N):
        for m, d in R.items():
            ps = np.array(d['ps']); s = np.array(d['s'], float); sn0 = np.array(d.get('sn') or d['s'], float); sn = np.concatenate([sn0, np.full(len(s) - len(sn0), -1e9)])
            tz1 = (d['tower_fz'][0] - d['fz_mean']) / (d['fz_sd'] or 1) if d['tower_fz'][0] is not None else -50
            have = set(k for k in d['tower_keys'] if k); new = np.array([k not in have for k in d['keys']])
            s2 = s.copy(); sn2 = sn.copy()
            for v in np.unique(ps[ps > 0]):
                g = np.flatnonzero(np.isclose(ps, v))
                if len(g) < 2: continue
                z = rng.standard_normal(len(g)); z = (z - z.mean()) / (z.std() + 1e-9); add = wmul * (np.std(s[g]) or 0.3) * z
                s2[g] += add; sn2[g] += add
            def first(sv, so):
                idx = np.flatnonzero(new); 
                if not len(idx): return None, False
                j = idx[np.argmax(so[idx])]; return j, sv[j] > tz1 + 1.5
            j0, g0 = first(s, sn); j1, g1 = first(s2, sn2)
            on += (g1 and not g0); off += (g0 and not g1); sw += (g0 and g1 and j0 != j1)
    print(f'w={wmul}xsd per 12 lists: new rank-1 inserts {on/N:.2f}, lost inserts {off/N:.2f}, swapped rank-1 VT row {sw/N:.2f}')
