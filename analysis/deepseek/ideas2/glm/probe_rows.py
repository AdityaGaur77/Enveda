# IDEAS2-glm probe: judge rank_rows / eng1_rows columns
import pandas as pd, os
root = r"C:\Users\adity\Downloads\Enveda"
rr = pd.read_parquet(os.path.join(root, "work", "out_v69-fair0", "rank_rows.parquet"))
print("rank_rows", rr.shape)
for c in sorted(rr.columns):
    print(c)
print("---")
er = pd.read_parquet(os.path.join(root, "work", "out_v69-fair0", "eng1_rows.parquet"))
print("eng1_rows", er.shape)
for c in sorted(er.columns):
    print(c)
