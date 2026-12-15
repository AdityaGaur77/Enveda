import pandas as pd, os
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
import glob
for f in ['natural_products.parquet','lotus_structure_genus.parquet','descriptors.parquet','candidate_joins.parquet']:
    p=os.path.join(D,f); d=pd.read_parquet(p)
    print('==',f,d.shape,'%.1f MB'%(os.path.getsize(p)/1e6))
    print(d.columns.tolist())
    print(d.head(4).to_string()[:1800]); print()
