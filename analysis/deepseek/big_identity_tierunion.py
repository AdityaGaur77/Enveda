"""Do the 894 appear in the 105.9 M PubChem tier under *either* key convention, and how many appear
under both? One exact scan of `pc_ik14.npy` (raw keys), matched against each truth's raw key and each
truth's tautomer-canonical key separately, so the counts are per-row rather than per-set.

  py -3.14 -X utf8 analysis/deepseek/big_identity_tierunion.py -> work/big_identity_tierunion.json
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
POP = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-pubchem-popularity-prior')


def main():
    t0 = time.time()
    T = pd.DataFrame(json.load(open(os.path.join(OUT, 'big_identity_canon.json')))['rows'])
    want = np.array(sorted(set(T.ik_raw) | set(T.ik_can)), dtype='S14')
    ik = np.load(os.path.join(POP, 'pc_ik14.npy'), mmap_mode='r')
    found = set()
    CH = 10_000_000
    for s in range(0, len(ik), CH):
        ch = np.asarray(ik[s:min(s + CH, len(ik))])
        h = np.isin(ch, want)
        if h.any():
            found |= {x.decode('ascii', 'ignore') for x in ch[h]}
        print(f'  scanned {min(s+CH, len(ik))}/{len(ik)} hit {len(found)} {time.time()-t0:.0f}s',
              flush=True)
    T['tier_raw'] = T.ik_raw.isin(found)
    T['tier_can'] = T.ik_can.isin(found)
    out = dict(n=len(T), tier_raw=int(T.tier_raw.sum()), tier_can=int(T.tier_can.sum()),
               tier_either=int((T.tier_raw | T.tier_can).sum()),
               tier_both=int((T.tier_raw & T.tier_can).sum()),
               tier_neither=int((~T.tier_raw & ~T.tier_can).sum()),
               raw_and_not_can=int((T.tier_raw & ~T.tier_can).sum()),
               can_and_not_raw=int((T.tier_can & ~T.tier_raw).sum()),
               missing_keys=T.loc[~(T.tier_raw | T.tier_can), 'key'].tolist())
    print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(os.path.join(OUT, 'big_identity_tierunion.json'), 'w'), indent=2)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
