import pandas as pd, numpy as np

coco = pd.read_pickle(r"ext/prvsiyan__coconut-casmi26-candidates/coco_meta.pkl")
print("coco keys", list(coco.keys()))
for k, v in coco.items():
    try:
        print(k, type(v), len(v), (v[:3] if isinstance(v, (list, np.ndarray)) else v))
    except Exception as e:
        print(k, type(v), repr(e))
