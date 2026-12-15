"""Match stardj 'massbank' rows to the local MassBank dump (ext/massbank) to get record id, institution, licence.
Match = same InChIKey14 block + precursor m/z within 0.01 + same peak count and peak m/z within 0.002."""
import numpy as np, pandas as pd
R = 'C:/Users/adity/Downloads/Enveda'
s = pd.read_parquet(f'{R}/work/extlib/dl/stardj/extlib.parquet')
s['row'] = np.arange(len(s))
mb = pd.read_parquet(f'{R}/ext/massbank/spectra.parquet', columns=['spectrum_id', 'source_institution', 'inchikey', 'precursor_mz', 'mzs', 'license', 'copyright', 'instrument_type', 'adduct'])
mb['k14'] = mb.inchikey.str[:14]
g = {k: d for k, d in mb.groupby('k14')}
out = []
for r in s.itertuples():
    best = None
    d = g.get(r.inchikey14)
    if d is not None:
        for q in d.itertuples():
            if q.precursor_mz is None or not np.isfinite(q.precursor_mz) or abs(q.precursor_mz - r.precursor_mz) > 0.01:
                lvl = 1
            else:
                lvl = 2
                a = np.asarray(q.mzs); b = np.asarray(r.mz)
                if len(a) == len(b) and (len(a) == 0 or np.max(np.abs(np.sort(a) - np.sort(b))) < 0.002):
                    lvl = 3
            if best is None or lvl > best[0]:
                best = (lvl, q.spectrum_id, q.source_institution, q.license, q.instrument_type)
    out.append((r.row, r.lib) + (best if best else (0, None, None, None, None)))
o = pd.DataFrame(out, columns=['row', 'lib', 'mlevel', 'mb_id', 'inst', 'license', 'instr'])
o.to_parquet(f'{R}/work/extlib/stardj_massbank_match.parquet', index=False)
print(pd.crosstab(o.lib, o.mlevel))
x = o[o.mlevel == 3]
print(x.license.value_counts(dropna=False))
print(x.inst.value_counts().head(25))
print(x.instr.value_counts().head(15))
