import glob, os
import pyarrow.parquet as pq

R = r'C:\Users\adity\Downloads\Enveda'
cands = []
for root in (os.path.join(R, 'work'), os.path.join(R, 'analysis', 'deepseek', 'work')):
    for p in glob.glob(os.path.join(root, '**', '*.parquet'), recursive=True):
        try:
            sch = pq.read_schema(p)
            cols = set(sch.names)
        except Exception:
            continue
        if 'ms2_mzs' in cols or ('mz' in cols and 'it' in cols):
            cands.append(p)
print(len(cands), 'parquet files with ms2 arrays')
hits = []
for p in cands[:400]:
    try:
        t = pq.read_table(p, columns=None)
        cn = t.column_names
        midcol = 'molecule_id' if 'molecule_id' in cn else ('mid' if 'mid' in cn else None)
        if midcol is None:
            continue
        mids = set(t.column(midcol).to_pylist()[:5000])
        if any(m.startswith('m_s') for m in mids):
            hits.append((p, len(mids)))
    except Exception:
        continue
for p, n in hits[:30]:
    print('HIT', p, n)
print('done')
