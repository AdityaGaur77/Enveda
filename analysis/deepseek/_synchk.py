import ast
for f in ["run_glsim.py", "run_channel.py"]:
    p = rf"C:/Users/adity/Downloads/Enveda/analysis/deepseek/{f}"
    ast.parse(open(p, encoding="utf-8").read())
    print(f, "syntax ok")
