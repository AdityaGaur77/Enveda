import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def dump(path, max_out=6000):
    with open(path, encoding='utf-8') as f:
        nb = json.load(f)
    print("=" * 100)
    print("NOTEBOOK:", path)
    print("=" * 100)
    for i, cell in enumerate(nb.get('cells', [])):
        ct = cell.get('cell_type')
        src = ''.join(cell.get('source', []))
        print(f"\n----- cell {i} [{ct}] -----")
        print(src)
        if ct == 'code':
            outs = cell.get('outputs', [])
            if not outs:
                print("   [no output]")
            for o in outs:
                ot = o.get('output_type')
                if ot == 'stream':
                    txt = ''.join(o.get('text', []))
                    print("   [stream]", txt[:max_out], "..." if len(txt) > max_out else "")
                elif ot in ('execute_result', 'display_data'):
                    data = o.get('data', {})
                    if 'text/plain' in data:
                        txt = ''.join(data['text/plain'])
                        print("   [result]", txt[:max_out], "..." if len(txt) > max_out else "")
                    if 'text/html' in data:
                        txt = ''.join(data['text/html'])
                        # strip html tags crudely
                        import re
                        txt = re.sub(r'<[^>]+>', ' ', txt)
                        txt = re.sub(r'\s+', ' ', txt)
                        print("   [html]", txt[:1500], "..." if len(txt) > 1500 else "")
                    if 'image/png' in data:
                        print("   [image/png present]")
                elif ot == 'error':
                    print("   [error]", o.get('ename'), o.get('evalue'))

base = r'C:\Users\adity\Downloads\Enveda\ref_notebooks\new1130'
dump(base + r'\pablodiegoo_casmi26-mrr-rank1-asymmetry-and-tautomer-audit\casmi26-mrr-rank1-asymmetry-and-tautomer-audit.ipynb')
dump(base + r'\orel1986_mrr25-recall-ceiling-rank-cliff-slots\mrr25-recall-ceiling-rank-cliff-slots.ipynb')
dump(base + r'\bytetraveller_casmi-2026-where-the-mrr-actually-comes-from\casmi-2026-where-the-mrr-actually-comes-from.ipynb')
