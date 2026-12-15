import os

p = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\out_class3\glsim_rank.json"
if os.path.exists(p):
    os.remove(p)
print("cleared:", not os.path.exists(p))
