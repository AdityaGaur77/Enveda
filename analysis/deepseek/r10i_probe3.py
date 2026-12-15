import pickle, numpy as np, json
W='analysis/deepseek/work/'
for f in ['r8_tims_scores_300.pkl','r5_scores_300.pkl','r8_full.pkl']:
    with open(W+f,'rb') as fh: s=pickle.load(fh)
    print('\n===',f,type(s))
    if isinstance(s,dict):
        for k,v in s.items():
            print(' key',k,type(v), (len(v) if hasattr(v,'__len__') else ''))
        rows=s.get('rows')
        if isinstance(rows,list) and rows:
            print(' row0 keys', list(rows[0].keys()))
            for k,v in rows[0].items():
                if isinstance(v,(list,np.ndarray)):
                    print('   ',k,len(v), np.asarray(v)[:4])
                else:
                    print('   ',k,v)
        else:
            print(' rows type', type(rows))
            if isinstance(rows,dict):
                for k,v in rows.items():
                    print('  ',k, type(v), str(v)[:200])
