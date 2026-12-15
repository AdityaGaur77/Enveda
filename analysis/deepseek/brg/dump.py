import os, glob, json

def dump(f, maxdepth=4):
    print('='*100)
    print(f, os.path.getsize(f))
    try:
        j = json.load(open(f, encoding='utf-8'))
    except Exception as e:
        print('ERR', e); return
    def walk(o, d=0, key=''):
        pad = '  '*d
        if d > maxdepth:
            print(pad, key, '...'); return
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (dict, list)):
                    print(pad, k, type(v).__name__, len(v))
                    walk(v, d+1, k)
                else:
                    s = repr(v)
                    print(pad, k, ':', s[:200])
        elif isinstance(o, list):
            if o and isinstance(o[0], dict):
                print(pad, '[0] keys:', list(o[0].keys())[:20])
                walk(o[0], d+1, '[0]')
                if len(o) > 1:
                    print(pad, '[1]')
                    walk(o[1], d+1, '[1]')
            else:
                print(pad, 'list of', len(o), 'sample:', repr(o[:5])[:300])
    walk(j)

for f in ['work/out_gnet/000-v66ag-proof.json',
          'work/out_gnet/apex_extlib_audit.json',
          'work/out_gnet/aprior_audit.json',
          'work/out_gnet/c2a_real_audit.json',
          'work/out_gnet/candidate_audit.json',
          'work/out_gnet/e160_0524_strat_k1_6p_h1n1_audit.json',
          'work/out_gnet/e180x_audit.json',
          'work/out_gnet/execution_receipt.json',
          'work/out_gnet/experiment_audit.json',
          'work/out_gnet/experiment_verification.json',
          'work/out_gnet/fr3to25_audit.json',
          'work/out_gnet/frozen_run_info.json']:
    dump(f)
