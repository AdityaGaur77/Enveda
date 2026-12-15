from pathlib import Path
for n in ['run_twostep.py','run_reach.py','vt_lib.py','out_class3/reach_twostep.csv',
          'kimi_vt2.log','_r2_vt_core_decoded.py','out_class3/reach_one.csv']:
    p = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek") / n
    print(n, p.stat().st_size if p.exists() else "MISSING")
