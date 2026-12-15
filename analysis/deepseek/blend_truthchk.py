import json, sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
d = json.loads(open(sys.argv[1], encoding='utf-8').read())
bad = [(m['mid'], m['truth'], len(m['smis'])) for m in d if not (0 <= m['truth'] < len(m['smis']))]
print('n', len(d), 'bad truth idx', len(bad), bad[:5])
print('len(smis)', Counter(len(m['smis']) for m in d).most_common(8))
print('truth dist top', Counter(min(m['truth'], 40) for m in d).most_common(8))
