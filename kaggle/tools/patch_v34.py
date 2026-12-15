"""v34 = v33 + PubChem depositor (vendor) bonus in all popularity priors.

Bonus in popularity units: VEND_W_NPSPEC*[NP-specialist vendor] + VEND_W_BIOACT*[bioactive-library vendor]
+ VEND_W_TCM*[TCM DB] + VEND_W_LNVEND*log1p(vendor records). Panel conditional logit suggests about (2, 2, 2, 1).
Applied to: engine-1 popularity re-rank (c13), PubChem-only channel (c08 worker), final popularity term (c19).
"""
D = r'C:/Users/adity/Downloads/Enveda/kaggle/nb_src/v34/'
BS = chr(92)
NL = BS + 'n'


def patch(fn, old, new, count=1):
    s = open(D + fn, encoding='utf-8').read()
    assert s.count(old) == count, (fn, old[:80], s.count(old))
    open(D + fn, 'w', encoding='utf-8', newline='\n').write(s.replace(old, new))


# knobs + environment for the PubChem worker processes
patch('c02b.py', "    FINAL_POP_LAM=0.0,",
      "    VEND_W_NPSPEC=0.0, VEND_W_BIOACT=0.0, VEND_W_TCM=0.0, VEND_W_LNVEND=0.0,   # v34 vendor bonus (pop units)\n"
      "    FINAL_POP_LAM=0.0,")
patch('c02b.py', "print('v30 CFG', CFG)\n",
      "VEND_W = [CFG['VEND_W_NPSPEC'], CFG['VEND_W_BIOACT'], CFG['VEND_W_TCM'], CFG['VEND_W_LNVEND']]\n"
      "VEND_DIR = os.path.dirname(find('pc_vflags.npy')) if any(VEND_W) else ''\n"
      "os.environ['CASMI_VEND_DIR'] = VEND_DIR; os.environ['CASMI_VEND_W'] = ','.join(str(w) for w in VEND_W)\n"
      "def vend_bonus(vf, nv):\n"
      "    vf = np.asarray(vf).astype(np.int64); nv = np.asarray(nv).astype(np.float64)\n"
      "    return (VEND_W[0] * ((vf & 1) > 0) + VEND_W[1] * ((vf & 2) > 0) + VEND_W[2] * ((vf & 16) > 0)\n"
      "            + VEND_W[3] * np.log1p(nv))\n"
      "print('v30 CFG', CFG)\n")

# PubChem worker: load the arrays and add the bonus to pop
patch('c08.py',
      "_POP_DIR = os.environ.get('CASMI_POP_DIR'); ",
      "_VD = os.environ.get('CASMI_VEND_DIR', ''); _VW = [float(x) for x in os.environ.get('CASMI_VEND_W', '0,0,0,0').split(',')]" + NL
      + "_POP_DIR = os.environ.get('CASMI_POP_DIR'); ")
patch('c08.py',
      "        _W['lp'] = np.load(os.path.join(_POP_DIR, 'pc_lpmid.npy'), mmap_mode='r')" + NL,
      "        _W['lp'] = np.load(os.path.join(_POP_DIR, 'pc_lpmid.npy'), mmap_mode='r')" + NL
      + "    if _VD and any(_VW):" + NL
      + "        _W['vf'] = np.load(os.path.join(_VD, 'pc_vflags.npy'), mmap_mode='r')" + NL
      + "        _W['nv'] = np.load(os.path.join(_VD, 'pc_nvend.npy'), mmap_mode='r')" + NL)
pop_line = ("    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32)) "
            "if use_pop else np.zeros(n, np.float32)" + NL)
patch('c08.py', pop_line,
      pop_line
      + "    if use_pop and 'vf' in _W:" + NL
      + "        _vf = np.asarray(_W['vf'][a0:a0 + n]).astype(np.int64)" + NL
      + "        pop = pop + np.float32(_VW[0]) * ((_vf & 1) > 0) + np.float32(_VW[1]) * ((_vf & 2) > 0) "
        "+ np.float32(_VW[2]) * ((_vf & 16) > 0) + np.float32(_VW[3]) * np.log1p(np.asarray(_W['nv'][a0:a0 + n], np.float32))" + NL)

# engine-1 popularity re-rank
patch('c13.py', "assert len(POOL_POP) == len(P.key), (len(POOL_POP), len(P.key))\n",
      "assert len(POOL_POP) == len(P.key), (len(POOL_POP), len(P.key))\n"
      "if any(VEND_W):\n"
      "    POOL_POP = POOL_POP + vend_bonus(np.load(find('pool_vflags.npy')), np.load(find('pool_nvend.npy')))\n"
      "    print('v34 vendor bonus on pool popularity, weights', VEND_W)\n")

# final popularity term
patch('c19.py', "    POPK = dict(zip(_pk, _ls + _lp))\n",
      "    _pp = _ls + _lp\n"
      "    if any(VEND_W):\n"
      "        _pp = _pp + vend_bonus(np.load(find('pool_vflags.npy')), np.load(find('pool_nvend.npy')))\n"
      "    POPK = dict(zip(_pk, _pp))\n")
print('patched v34')
