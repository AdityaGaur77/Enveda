import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
for p in sys.argv[1:]:
    try:
        t = open(p, encoding='utf-8', errors='replace').read()
    except OSError as e:
        print(f'--- {p}: {e}')
        continue
    lines = t.split('\n')
    print(f'===== {p} ({len(lines)} lines) tail =====')
    for line in lines[-int(sys.argv[0] if False else 30):]:
        print(line[:220])
