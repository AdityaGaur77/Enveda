"""So the decoded keys match. The bug must be in tierens_run.job's key test:
`keys = np.array([W['ik'][lo+i]...]); key in keys` — numpy array of np.bytes_ vs a str key.
`key in keys` on a numpy array of bytes_ does an elementwise == against the str 'AHSCPFJTOKRTJP'
which yields False for bytes_ != str. big_depth used a Python list of decoded str. Test both."""
import numpy as np

key = "AHSCPFJTOKRTJP"
arr = np.array([b'JYQBYHVBMKIROT', b'AHSCPFJTOKRTJP'])
lst = ['JYQBYHVBMKIROT', 'AHSCPFJTOKRTJP']
print("np.bytes_ array, key in arr:", key in arr)
print("str list, key in lst:", key in lst)
print("(key == arr):", (arr == key)[:2], "any:", bool((arr == key).any()))
