import json, os
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
d = json.load(open(os.path.join(W, 'r14p_report_tab.json')))
print(json.dumps(d, indent=1))
