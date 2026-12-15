import json, os
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
d = json.load(open(os.path.join(W, 'r14p_price_grid.json')))
for k, v in d.items():
    print('==', k)
    for b, r in v.items():
        print(f"  {b:36s} fires {r['fires']:3d} resc {r['resc']:3d} brk {r['brk']:3d} "
              f"{r['base']:.4f}->{r['new']:.4f} {r['dm']:+.2f}pp")
