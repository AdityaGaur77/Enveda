import subprocess
env = None
cmds = [
    ['kaggle', 'kernels', 'list', '--competition', 'enveda-CASMI26-molecule-id-mass-spectra',
     '--sort-by', 'scoreDescending', '--page-size', '40'],
    ['kaggle', 'competitions', 'leaderboard', '-c', 'enveda-CASMI26-molecule-id-mass-spectra', '--show', '25'],
]
for c in cmds:
    r = subprocess.run(c, capture_output=True, text=True)
    print('=' * 20, ' '.join(c[:4]))
    print(((r.stdout or '') + (r.stderr or ''))[:4000])
