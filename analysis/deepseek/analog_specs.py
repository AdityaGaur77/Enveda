from pathlib import Path
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sp = pd.read_parquet(ROOT / 'analysis/deepseek/work/big_depth_tims_spectra.parquet')
print('adducts', sp.adduct.astype(str).value_counts().to_dict())
print('modes', sp.ionization_mode.astype(str).value_counts().to_dict())
print('instruments', sp.instrument_type.astype(str).value_counts().to_dict())
print('peaks', sp.ms2_mzs.map(len).describe().to_dict())
print('spectra per key', sp.groupby('inchikey14').size().describe().to_dict())
print(sp[['inchikey14','adduct','precursor_mz']].head(8).to_string())

tr = pd.read_parquet(ROOT / 'data/train.parquet', columns=['inchikey14','adduct','ionization_mode'])
print('\ntrain adducts', tr.adduct.astype(str).value_counts().head(12).to_dict())
print('train modes', tr.ionization_mode.astype(str).value_counts().to_dict())
print('train instruments', pd.read_parquet(ROOT / 'data/train.parquet', columns=['instrument_type']).instrument_type.astype(str).value_counts().head(12).to_dict())
