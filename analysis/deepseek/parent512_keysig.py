import inspect, sys
sys.path.insert(0, r"ext/ahmedberatozer__casmi26-v3-models/code")
from casmi import chem
print(inspect.signature(chem.score_key))
print(inspect.getsource(chem.score_key)[:1500])
