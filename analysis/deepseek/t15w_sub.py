import glob, os
for p in sorted(glob.glob(r'C:\Users\adity\Downloads\Enveda\work\agentlogs\submit_p531*.log')):
    t = open(p, encoding='utf8', errors='replace').read().strip().replace('\n', ' | ')
    print(os.path.basename(p), '::', t[:300])
