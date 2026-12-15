import json, os
root = r"C:\Users\adity\Downloads\Enveda"
b = json.load(open(os.path.join(root, "work/r1bench/bench_npc.json")))
m = b[0]
print("cand keys:", list(m["cands"][0]))
print("n cands:", len(m["cands"]))
print("cand sample:", {k: m["cands"][0][k] for k in m["cands"][0]})
for tag in ["neural_best_validation_model_npc", "neural_specbridge_sverse_npc", "neural_synth_npc"]:
    d = json.load(open(os.path.join(root, f"work/r1bench/scores_{tag}.json")))
    k = m["mid"]
    if k in d:
        kk = list(d[k])[:2]
        print(tag, "value type:", type(d[k][kk[0]]).__name__, "sample:", {x: d[k][x] for x in kk})
        print("  n keys for mol:", len(d[k]), "vs cands:", len(m["cands"]))
gl = json.load(open(os.path.join(root, "work/r1bench/scores_glacier_ftA_bench_npc.json")))
print("glacier mols:", len(gl), "first mol entries:", len(list(gl[m["mid"]].items())) if m["mid"] in gl else 0)
print("glacier value type:", type(list(gl[list(gl)[0]].values())[0]).__name__)
print("glacier sample:", list(gl[list(gl)[0]].items())[:2])
