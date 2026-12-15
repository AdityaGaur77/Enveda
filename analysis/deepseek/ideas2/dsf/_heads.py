import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
files = ['big_isomer','big_posiso','an_ret','an_slots','an_order','an_reverse','an_frag','an_np','an_pool','an_gen']
for f in files:
    p = f'analysis/deepseek/{f}.md'
    try:
        lines = open(p, encoding='utf-8').read().splitlines()
    except FileNotFoundError:
        print('MISSING', p)
        continue
    print('=== ' + f)
    print('\n'.join(lines[:28]))
    print()
