import subprocess
r = subprocess.run(['kaggle', 'competitions', 'submissions', '-c', 'enveda-CASMI26-molecule-id-mass-spectra'],
                   capture_output=True, text=True)
lines = ((r.stdout or '') + (r.stderr or '')).splitlines()
for l in lines[:9]:
    print(l[:200])
