p='analysis/deepseek/r8_score_tims.py'
s=open(p).read()
s=s.replace("keys = g.skey.tolist(); smiles = g.smiles.tolist()",
            "keys = g.ck.tolist(); smiles = g.smiles.tolist()")
open(p,'w').write(s)
print('ok', "g.ck" in s)
