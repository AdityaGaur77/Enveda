import pandas as pd, os
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
for f in sorted(os.listdir(D)):
    print(f, round(os.path.getsize(os.path.join(D, f)) / 1e6, 2), 'MB')
npd = pd.read_parquet(os.path.join(D, 'natural_products.parquet'))
print(npd.shape, list(npd.columns))
print(npd.head(3).to_string()[:2000])
g = pd.read_parquet(os.path.join(D, 'lotus_structure_genus.parquet'))
print('\ngenus', g.shape, list(g.columns))
print(g.head(3).to_string())
