"""Structural part: FROZEN_B64 hash + stage list for every ref notebook and ours."""
import glob, os, re, json, hashlib, base64, sys, io, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'


def cells_src(nb):
    out = []
    for c in nb.get('cells', []):
        if c.get('cell_type') != 'code':
            continue
        s = c.get('source')
        out.append(''.join(s) if isinstance(s, list) else (s or ''))
    return out


def find_frozen(srcs):
    """Return (sha1_of_decoded, ncells, nbytes) of the FROZEN_B64 blob."""
    hits = []
    for s in srcs:
        for m in re.finditer(r'FROZEN_B64\s*=\s*[rbu]*[\'"]', s):
            # take the literal that follows
            i = m.end()
            j = s.find("'''", i)
            if j == -1 or j - i > 5:
                j = s.find('"""', i)
            if j == -1 or j - i > 5:
                # single-quoted long string: scan to closing quote
                j = s.find("'", i)
                if j == -1:
                    j = s.find('"', i)
                blob = s[i:j]
            else:
                blob = s[i:j]
            blob = blob.strip()
            try:
                raw = base64.b64decode(blob, validate=False)
            except Exception:
                continue
            if raw[:1] not in (b'{', b'['):
                continue
            hits.append((hashlib.sha1(raw).hexdigest()[:12], raw))
    return hits


def stage_sig(srcs):
    """Coarse stage signature: which of the known rank-1 writers appear."""
    txt = '\n'.join(srcs)
    sig = {}
    keys = ['ENABLE_EXTLIB2', 'EXTLIB_TAU', 'EXTLIB_TIER2_TAU', '_AXV_MODE', 'RR8', "V8 =", "V8=",
            'APRIOR_KEEP1', '_NPX_ALT_MIN', 'NPX_LAM', 'N1C_TAU', 'ENABLE_VT', 'VT_RULE', 'E180X',
            'PHYSICAL', 'PROVENANCE', 'MASS_ON', 'NEURAL_K']
    for k in keys:
        if k in txt:
            sig[k] = 1
    return sig


rows = []
nbs = sorted(glob.glob(os.path.join(R, 'ref_notebooks', '**', '*.ipynb'), recursive=True))
nbs += sorted(glob.glob(os.path.join(R, 'kaggle', 'a511-nist', '*.ipynb')))
for p in nbs:
    try:
        nb = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        print('ERR', p, e)
        continue
    srcs = cells_src(nb)
    hits = find_frozen(srcs)
    hs = sorted(set(h[0] for h in hits))
    ncell = sorted(set(len(json.loads(h[1]).get('cells', [])) for h in hits))
    rows.append(dict(path=os.path.relpath(p, R), code_cells=len(srcs), frozen=','.join(hs) or '-',
                     frozen_cells=','.join(map(str, ncell)) or '-', stage=stage_sig(srcs)))

print('%-96s %4s %-14s %6s' % ('notebook', 'code', 'frozen_sha1', 'cells'))
cnt = collections.Counter()
for r in rows:
    cnt[r['frozen']] += 1
    print('%-96s %4d %-14s %6s' % (r['path'][:96], r['code_cells'], r['frozen'], r['frozen_cells']))
print()
print('frozen hash counts:', dict(cnt))
json.dump(rows, open(os.path.join(R, 'analysis', 'deepseek', 'fusion_struct.json'), 'w'), indent=1)
