import pandas as pd, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
df = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\data\test.parquet")
df["n_ce"] = df.collision_energy_ev.apply(len)
g = df.groupby("molecule_id")
rows = []
for mid, sub in g:
    m = sub[sub.n_ce > 1]
    ind = sub[sub.n_ce == 1]
    ind_ce = set(tuple(x) for x in ind.collision_energy_ev)
    rows.append(dict(mid=mid, has_merged=len(m) > 0, n_ind=len(ind),
                     has20=(20.0,) in ind_ce, has40=(40.0,) in ind_ce, has60=(60.0,) in ind_ce,
                     mode=set(sub.ionization_mode), n_spec=len(sub)))
r = pd.DataFrame(rows)
print("molecules:", len(r))
print("with merged:", int(r.has_merged.sum()), " merged+>=1 individual:", int((r.has_merged & (r.n_ind > 0)).sum()),
      " merged-only:", int((r.has_merged & (r.n_ind == 0)).sum()))
trio = r.has_merged & r.has20 & r.has40 & r.has60
inc = r.has_merged & (r.n_ind > 0) & ~trio
print("full trio+merged:", int(trio.sum()), " merged+subset (no CE20 ind):", int(inc.sum()))
print("no merged at all:", int((~r.has_merged).sum()))
# board-share estimate: merged-bearing among positives [M+H]+ molecules only (ICE/GL applies there)
pos = df[df.ionization_mode == "positive"].molecule_id.unique()
print("positive-mode molecules:", len(pos), " of them merged-bearing:",
      int(r[r.mid.isin(pos)].has_merged.sum()))
