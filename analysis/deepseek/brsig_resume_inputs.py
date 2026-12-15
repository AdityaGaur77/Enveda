import json
import os
import pickle

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
p = W + "brsig_ice_out.json.detail.pkl"
if not os.path.exists(p):
    print("no ice detail pickle; full rerun needed")
    done = set()
else:
    try:
        d = pickle.load(open(p, "rb"))
        done = set(d.keys())
        print("ice detail mids done:", len(done))
    except Exception as e:
        print("pickle unreadable:", repr(e)[:200])
        done = set()
inp = json.load(open(W + "brsig_ice_in_all.json"))
todo = [m for m in inp if str(m["mid"]) not in done]
print("remaining mids:", len(todo), "of", len(inp))
json.dump(todo, open(W + "brsig_ice_in_resume.json", "w"))
