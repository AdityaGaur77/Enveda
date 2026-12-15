import json, sys
d = json.load(open(sys.argv[1], encoding='utf-8'))
tests = d.get('tests') or d.get('surface') or []
for t in tests:
    if isinstance(t, dict):
        print(t.get('label'), '| fire', t.get('fire'), '| fr', t.get('fire_rate'), '| r1wrong', t.get('rank1_wrong_rate'),
              '| r2right', t.get('rank2_right_rate'), '| dRR', t.get('delta_rr_mean'), '| dall', t.get('delta_rr_over_all'),
              '| ci', t.get('delta_rr_ci90'))
print('other keys:', [k for k in d if k not in ('tests', 'surface')])
