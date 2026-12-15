import os, glob
here = os.path.dirname(os.path.abspath(__file__))
print("here", here)
print("listing", sorted(os.listdir(here))[:20])
print("mini listing", sorted(os.listdir(os.path.join(here, "mini")))[:20] if os.path.isdir(os.path.join(here, "mini")) else "NO mini DIR")
print("exists", os.path.exists(os.path.join(here, "mini", "mini_train.parquet")))
