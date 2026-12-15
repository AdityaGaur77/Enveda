import glob, os, time

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"
for f in sorted(glob.glob(W + "/score_*.log")):
    t = open(f, errors="ignore").read()
    print(os.path.basename(f), "done:", t.count("done "), "saved:", "saved" in t,
          "mtime:", time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(f))))
