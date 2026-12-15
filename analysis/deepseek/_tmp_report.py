import json, numpy as np
a=json.load(open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\r8_tims_analysis.json'))
for name in ['cp','v11','fused','san']:
    s=a['arms'][name]
    print('==',name)
    for k in ['n','n_present','presence','top1','top5','top25','median','mrr25_present','mrr25_all','top25_all','top1_all','top5_all','top25_all_ci','mrr25_all_ci','top25_present_ci','mrr25_present_ci','median_ci','random_top25_all','random_mrr25_all','delta_top25_vs_san','delta_top25_vs_san_ci','delta_mrr25_vs_san','delta_mrr25_vs_san_ci']:
        if k in s: print(' ',k,':',s[k])
print('==buckets')
for b,v in a['by_bucket'].items():
    print(b,'n=',v['n'])
    for arm in ['cp','v11','fused','san']:
        if arm in v:
            s=v[arm]
            print(' ',arm,'n_present',s['n_present'],'top1',round(s['top1'],3),'top25',round(s['top25'],3),'median',s['median'],'mrr25',round(s['mrr25_present'],3))
print('==jitter')
print(a['jitter_control'])
# per query ranks for present ones
per=a['per_query']
present=[p for p in per if p.get('rank_cp') is not None]
print('present queries',len(present))
for p in present:
    print(' ',p['qk'], 'n_scored',p['n_scored'],'full',p.get('full'),'cp',p['rank_cp'],'v11',p['rank_v11'],'fused',p['rank_fused'],'san',p['rank_san'])
