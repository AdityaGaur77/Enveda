import pandas as pd, os, json
d = 'analysis/deepseek/p524_kaggle_out/'
for f in sorted(os.listdir(d)):
    if f.endswith('.csv'):
        try:
            x = pd.read_csv(os.path.join(d, f))
        except Exception as e:
            print(f, 'ERR', e); continue
        print('==', f, x.shape)
        print(list(x.columns)[:40])
        print(x.head(2).to_string()[:900])
        print()
