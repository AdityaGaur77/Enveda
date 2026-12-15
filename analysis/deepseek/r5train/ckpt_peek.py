import json
import torch

for name in ("best_validation_v11_isomercross.pt", "final_v11_isomercross.pt"):
    p = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\v11ck\\" + name
    sd = torch.load(p, map_location="cpu", weights_only=False)
    print("=" * 60)
    print(name, type(sd))
    if isinstance(sd, dict):
        ks = list(sd.keys())
        print("top keys:", ks[:12], "... total", len(ks))
        for k in ks:
            v = sd[k]
            if isinstance(v, dict):
                print(" ", k, "dict ->", list(v.keys())[:8])
            elif isinstance(v, (int, float, str)):
                print(" ", k, "=", v)
            else:
                print(" ", k, type(v))
