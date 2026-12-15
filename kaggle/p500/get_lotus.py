import io, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
import pandas as pd
api = KaggleApi()
api.authenticate()
dst = r'C:\Users\adity\AppData\Local\Temp\opencode\np'
os.makedirs(dst, exist_ok=True)
api.dataset_download_files('qwertykeypadapple/casmi26-lotus-candidates', path=dst, unzip=True, quiet=False)
for root, _, files in os.walk(dst):
    for f in files:
        p = os.path.join(root, f)
        print(f, os.path.getsize(p))
df = pd.read_parquet(os.path.join(dst, 'candidates_lotus.parquet'))
print('shape', df.shape)
print('cols', df.columns.tolist())
print(df.head(3).to_string()[:1500])
