import json
ROOT = r'C:/Users/adity/Downloads/Enveda/work/hardbench'
for f in ('baseline_report.json', 'step2_report_ens.json', 'deploy_eval_report.json'):
    d = json.load(open(f'{ROOT}/{f}'))
    print('===', f, type(d))
    if isinstance(d, dict):
        for k, v in d.items():
            s = json.dumps(v)
            print(' ', k, s[:300])
    else:
        print(json.dumps(d)[:1500])
