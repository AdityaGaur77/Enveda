import sys
import numpy as np
print("numpy", np.__version__)
print("bitwise_count", hasattr(np, "bitwise_count"))
try:
    import pandas as pd
    print("pandas", pd.__version__)
except Exception as e:
    print("pandas FAIL", e)
try:
    import pyarrow
    print("pyarrow", pyarrow.__version__)
except Exception as e:
    print("pyarrow FAIL", e)
