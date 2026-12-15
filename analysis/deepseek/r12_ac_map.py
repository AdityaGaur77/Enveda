"""How do libraryIdent (query_scan) and spectra_metadata (row_uid) map to the feature table?

Also: does the libIdent library set contain NIST (prohibited) and how many unique structures?
"""
import csv, gzip, pathlib, collections

AC = pathlib.Path(__file__).resolve().parents[2] / 'research' / 'scrape' / 'acanth'

# 1) libIdent_pos.tsv
rows = list(csv.DictReader((AC / 'libIdent_pos.tsv').open(encoding='utf8', errors='replace'), delimiter='\t'))
print('libIdent_pos rows', len(rows))
qs = [int(r['query_scan']) for r in rows]
print('query_scan range', min(qs), max(qs), 'unique', len(set(qs)))
print('library_name top:', collections.Counter(r['library_name'] for r in rows).most_common(20))
print('n unique library_InChIKey', len(set(r['library_InChIKey'] for r in rows)))
print('n unique library_SMILES', len(set(r['library_SMILES'] for r in rows)))
print('n unique query_mz', len(set(r['query_mz'] for r in rows)))
print('cosine range', min(float(r['cosine']) for r in rows), max(float(r['cosine']) for r in rows))
print('example rows:')
for r in rows[:2]:
    print('   ', {k: r[k][:60] for k in ('library_compound_name','library_mz','cosine','ppm_error','matched_peaks','query_scan','query_mz','query_filename','library_name','library_pathway','library_superclass','library_class','usi')})

# 2) feature ids in relaxed_pos
with gzip.open(AC / 'relaxed_pos.csv.gz', 'rt', encoding='utf8', errors='replace') as f:
    rd = csv.DictReader(f)
    fid, ppm = [], []
    for r in rd:
        fid.append(int(r['FEATURE_ID']))
        ppm.append(float(r['PEPMASS']))
print('\nrelaxed_pos FEATURE_ID range', min(fid), max(fid), 'n', len(fid))
import bisect
print('query_scan values that are valid FEATURE_IDs:', sum(1 for q in set(qs) if q in set(fid)), 'of', len(set(qs)))

# 3) spectra_metadata row_uid
sm = list(csv.DictReader((AC / 'spectra_metadata.tsv').open(encoding='utf8', errors='replace'), delimiter='\t'))
uid = [r['row_uid'] for r in sm]
print('\nspectra_metadata rows', len(sm))
# format: <prefix>_<date>_<num>_<num>
parts = [u.split('_') for u in uid]
print('uid part counts', collections.Counter(len(p) for p in parts))
for p in parts[:5]:
    print('   ', p)
# third component range
for pref in ('n', 'e', 'g'):
    third = sorted(int(p[2]) for p in parts if p[0] == pref and p[2].isdigit())
    if third:
        print(pref, 'third range', third[0], third[-1], 'n', len(third))
