import pandas as pd, json, os
for p in ["work/out_v69-fair0/rank_rows.parquet","work/out_v69-fair0/eng1_rows.parquet"]:
    try:
        d=pd.read_parquet(p)
        print("====",p,"shape",d.shape)
        print("cols:",list(d.columns))
        print(d.head(3).to_string()[:3000])
    except Exception as e:
        print("ERR",p,e)
    print()
# look at the neural score file value structure across specbridge variants
for p in ["work/r1bench/scores_neural_specbridge_msgym_aromatic_npc.json",
          "work/r1bench/scores_neural_specbridge_msnlib_npc.json",
          "work/r1bench/scores_neural_synth_npc.json",
          "work/r1bench/scores_neural_final_model.json"]:
    with open(p,encoding="utf-8") as f: d=json.load(f)
    k=list(d.keys())[0]
    v=d[k]
    sample=list(v.values())[:3]
    print(p,"n_mols",len(d),"first mol",k,"sample",sample)
