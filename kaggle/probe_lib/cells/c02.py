from casmi.spectra import clean_peaks
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
cfg = SearchCfg()
rows = []
for mid, sub in te.groupby('molecule_id', sort=False):
    nms = sub.nm.values[np.isfinite(sub.nm.values)]
    out = []
    if len(nms):
        target = float(np.median(nms))
        queries = []
        for r in sub.itertuples():
            m, v = clean_peaks(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64),
                               float(r.precursor_mz), 0.001, 512, 2.0)
            if len(m):
                queries.append((m.astype(np.float64), v.astype(np.float64), 1 if r.ionization_mode == 'positive' else -1))
        for ppm in (10.0, 20.0):
            cfg.ppm_win = ppm
            per = {}
            for q in queries:
                res, _ = L.direct_search([q], target, cfg)
                for s, d in res.items():
                    per.setdefault(s, []).append(d['max'])
            if per:
                break
        sc = {s: float(np.sum(v)) for s, v in per.items()}
        for s in sorted(sc, key=lambda s: -sc[s])[:25]:
            out.append(L.struct_smiles[s])
    rows.append((mid, ';'.join(out) if out else 'CCO'))
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
import shutil; shutil.rmtree('work', ignore_errors=True)
print('done', sub.shape, f'{time.time()-T0:.0f}s')
