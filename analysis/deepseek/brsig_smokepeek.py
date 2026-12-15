import pickle
for tag in ("ice", "gl"):
    try:
        d = pickle.load(open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/brsig_smoke_out.json.detail.pkl" if tag == "ice"
                             else r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/brsig_glsmoke_out.json.detail.pkl", "rb"))
        print(tag, "mids", list(d.keys()))
        m = d[list(d.keys())[0]]
        for smi, rec in list(m.items())[:2]:
            print("  ", smi[:30], "mean", rec["mean"], "n_spec", rec["n_spec"])
            for per in rec["per"][:2]:
                print("     si", per[0], "cond", per[1], "sim", round(per[2], 4), "npeaks", len(per[3]), per[3][:5], per[4][:5])
    except Exception as e:
        print(tag, "ERR", repr(e))
