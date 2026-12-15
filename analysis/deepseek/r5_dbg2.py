W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
deep = set(open(W + "/r5_deep1000_keys.txt").read().split())
ex = set(open(W + "/r5_keys_extra.txt").read().split())
print("deep", len(deep), "extras in deep", len(deep & ex))
