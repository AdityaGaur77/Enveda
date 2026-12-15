"""Schema/count peek at a neighbours parquet."""
import sys
from pathlib import Path

import pandas as pd

for name in sys.argv[1:]:
    p = Path(name)
    if not p.is_absolute():
        p = Path("analysis/deepseek/work") / p
    df = pd.read_parquet(p)
    print(p.name, df.shape, list(df.columns))
    print(df.head(3).to_string())
    if "key" in df:
        print("molecules", df.key.nunique(), "rows/mol", round(len(df) / df.key.nunique(), 2))
