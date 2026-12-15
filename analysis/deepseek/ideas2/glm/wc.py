import io
t = io.open(r"analysis/deepseek/ideas2_glm.md", encoding="utf-8").read()
print("words:", len(t.split()))
