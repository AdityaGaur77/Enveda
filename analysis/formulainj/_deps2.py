try:
    import pyarrow
    print('pyarrow', pyarrow.__version__)
except Exception as exc:
    print('pyarrow MISSING', exc)
try:
    import pandas as pd, numpy as np, tempfile, os
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'x.parquet')
    pd.DataFrame({'a': [1, 2]}).to_parquet(p)
    print('parquet ok', pd.read_parquet(p).a.tolist())
except Exception as exc:
    print('parquet FAIL', type(exc).__name__, exc)
