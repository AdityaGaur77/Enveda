"""Board pricing: translate bench arms into public-LB expectations.

Delta LB per molecule = 0.5 * [P(t2)*sens - P(t1)*ffr]; net flips per 400 = 400 * (P(t2)*sens - P(t1)*ffr).
One net rank-1 flip inside the scored ~125 = +0.004 LB; equivalently delta_LB = net_per_400 * 0.00125.
Board pair profile: P(t1), P(t2) assumed from p531-scale top-1/top-2 (0.50 / 0.10 base case, low/high variants).
"""
import json

OUT = r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r6_e1'
res = json.load(open(f'{OUT}/arms_results.json'))

GE2 = 345 / 400          # test.parquet molecules with >=2 E1 groups
PROFILES = {'base': (0.50, 0.10), 'strong': (0.55, 0.07), 'weak': (0.45, 0.13)}

for bench in ('bench_mix_bv', 'bench_npc_bv', 'panel_bv', 'panel_final'):
    if bench not in res:
        continue
    print(f'===== {bench} =====')
    for arm in ('e1_as_deployed', 'e1_tau_best', 'gate_plus_mean', 'strict_mg3_f1', 'mean', 'loose_mg2_f05'):
        a = res[bench].get(arm)
        if not a or a.get('sens') is None:
            continue
        line = (f"{arm:16s} bench dMRR {a['dMRR']:+.5f} CI [{a['ci'][0]:+.5f},{a['ci'][1]:+.5f}] "
                f"prec {'-' if a['precision'] is None else format(a['precision'], '.3f')} "
                f"sens {a['sens']:.3f} ffr {a['false_fire']:.3f}")
        for pname, (p1, p2) in PROFILES.items():
            dlb = 0.5 * (p2 * a['sens'] - p1 * a['false_fire'])
            net400 = 400 * (p2 * a['sens'] - p1 * a['false_fire'])
            line += f" | {pname}: dLB {dlb:+.4f} net/400 {net400:+.1f}"
        print(line)
    for j in ('jitter_e1', 'jitter_mean', 'jitter_gate_mean', 'jitter_tau'):
        a = res[bench].get(j)
        if a:
            print(f"{j:16s} sigma {a['sigma']} fit {a['fit_dMRR']:+.5f} test {a['test_dMRR']:+.5f}")
