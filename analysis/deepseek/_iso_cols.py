import io
import json

nb = json.load(io.open(r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb', encoding='utf-8'))
s = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
for k in ['collision', 'base_peak', 'instrument_type', 'ionization_mode', 'precursor_mz', 'adduct', 'ce_ev',
          'ms2_normalized_intensities', 'num_peaks']:
    print(f'{k:28s} {s.count(k)}')
print('total code chars', len(s))
