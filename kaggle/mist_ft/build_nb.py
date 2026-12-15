"""train_mist_ft.py -> casmi26-mist-ft.ipynb (edit the .py, then rerun this). python -I kaggle/mist_ft/build_nb.py"""
import json, os

D = os.path.dirname(os.path.abspath(__file__))
src = open(f'{D}/train_mist_ft.py', encoding='utf8').read()
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))  # noqa: E731
nb = dict(nbformat=4, nbformat_minor=5,
          metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                    'language_info': {'name': 'python'}},
          cells=[cell('markdown', '# casmi26 MIST fine-tune\nSpectrum -> Morgan r2 4096 fingerprint for FRIGID. '
                                  'Source of truth: kaggle/mist_ft/train_mist_ft.py (built by build_nb.py).'),
                 cell('code', '!nvidia-smi\nimport torch, sys; print(sys.version, torch.__version__, torch.cuda.device_count())'),
                 cell('code', src)])
json.dump(nb, open(f'{D}/casmi26-mist-ft.ipynb', 'w', encoding='utf8'), indent=1)
print('ok', len(src))
