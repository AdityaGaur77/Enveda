import sys
sys.stdout.reconfigure(encoding='utf-8')
for f in ['big_isomer.md','big_depth.md','big_posiso.md','classprior.md','generators.md','formula.md','next10.md','tierens.md','an_slots.md','big_presence.md','big_identity.md']:
    t = open('analysis/deepseek/'+f, encoding='utf-8').read()
    print('='*20, f, len(t))
    print(t[:1800])
    print()
