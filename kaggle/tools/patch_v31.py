"""One-off patch: turn nb_src/v31 (copy of v30, c02b already has FINAL_POP_LAM) into the final-popularity variant."""
D = r'C:/Users/adity/Downloads/Enveda/kaggle/nb_src/v31/'
BS = chr(92)  # backslash, kept out of literals so no shell or editor can collapse it


def patch(fn, old, new, count=1):
    s = open(D + fn, encoding='utf-8').read()
    assert s.count(old) == count, (fn, old[:70], s.count(old))
    open(D + fn, 'w', encoding='utf-8', newline='\n').write(s.replace(old, new))


# PubChem runner: return each listed candidate's popularity inside diag (return signature unchanged)
patch('c08.py',
      'out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k)' + BS + 'n',
      'out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); '
      "diag.setdefault('pop_list', []).append(float(pop[idx[j]]))" + BS + 'n')
q = BS + "'"
patch('c08.py',
      'res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get(' + q + 'fz_top' + q + '), **extra[mid])',
      'res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get(' + q + 'fz_top' + q + '), '
      'pc_pop=d.get(' + q + 'pop_list' + q + ', []), **extra[mid])')

# final list: popularity as an extra re-scorer of same-formula groups
patch('c19.py', "ALPHA, KRR = CFG['ALPHA'], CFG['KRR']\n",
      "ALPHA, KRR = CFG['ALPHA'], CFG['KRR']\n"
      "FINAL_POP_LAM = CFG['FINAL_POP_LAM']\n"
      "POPK = {}\n"
      "if FINAL_POP_LAM > 0:\n"
      "    _ls = np.load(find('pool_lsid.npy')).astype(np.float64); _lp = np.load(find('pool_lpmid.npy')).astype(np.float64)\n"
      "    _pk = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key']).key.values\n"
      "    assert len(_pk) == len(_ls)\n"
      "    POPK = dict(zip(_pk, _ls + _lp))\n"
      "    _npc = 0\n"
      "    for _p in (PC.values() if isinstance(PC, dict) else []):\n"
      "        for _k, _v in zip(_p.get('pc_keys', []), _p.get('pc_pop', [])):\n"
      "            if _k not in POPK:\n"
      "                POPK[_k] = float(_v); _npc += 1\n"
      "    print('v31 final popularity term: lam', FINAL_POP_LAM, '| pool keys', len(_pk), '| PubChem keys', _npc)\n")
patch('c19.py', "            if ice:\n",
      "            _pops = [POPK.get(k) for k in fk] if FINAL_POP_LAM > 0 else None\n"
      "            if _pops is not None and not ice:\n"
      "                try:\n"
      "                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_pops], [FINAL_POP_LAM], top_n=len(fsm))\n"
      "                    fsm = [fsm[i] for i in o]\n"
      "                except Exception as ex:\n"
      "                    print('final pop rerank failed', mid, repr(ex))\n"
      "            if ice:\n")
patch('c19.py',
      "                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g], [ICE_LAM, GL_LAM], top_n=len(fsm))\n",
      "                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g], [ICE_LAM, GL_LAM], top_n=len(fsm))\n"
      "                    if _pops is not None:\n"
      "                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g or {}, _pops], [ICE_LAM, GL_LAM, FINAL_POP_LAM], top_n=len(fsm))\n")
print('patched v31')
