import os, json
import pandas as pd
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
p = os.path.join(W, 'r14_plant_keys.parquet')
df = pd.read_parquet(p)
print('bytes', os.path.getsize(p), 'MB', round(os.path.getsize(p) / 1e6, 2))
print('rows', len(df), 'cols', list(df.columns))
print('plant', int(df.plant.sum()), 'nonplant', int(df.nonplant.sum()))
full = (r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out'
        r'\natural_product_knowledge_table\natural_products.parquet')
print('full MB', round(os.path.getsize(full) / 1e6, 2))
