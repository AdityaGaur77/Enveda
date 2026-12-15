import os, subprocess
env = dict(os.environ, PYTHONUTF8='1')
d = r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat'
r = subprocess.run(['kaggle', 'datasets', 'version', '-p', '.', '-m', 'add in_pc flag: PubChem tier membership', '--dir-mode', 'tar'],
                   cwd=d, capture_output=True, text=True, env=env)
print('rc', r.returncode)
print(((r.stdout or '') + (r.stderr or ''))[-2500:])
