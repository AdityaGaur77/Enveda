import subprocess
r = subprocess.run(['kaggle', 'competitions', 'submissions', '-c', 'enveda-CASMI26-molecule-id-mass-spectra', '--csv'],
                   capture_output=True, text=True)
print(((r.stdout or '') + (r.stderr or ''))[:2500])
