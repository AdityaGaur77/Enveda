import os

ROOT = r"C:\Users\adity\Downloads\Enveda"

print("== ext/fiora ==")
p = os.path.join(ROOT, "ext", "fiora")
if os.path.isdir(p):
    for r, d, files in os.walk(p):
        d[:] = d[:10]
        for f in files[:25]:
            fp = os.path.join(r, f)
            print(f"   {os.path.getsize(fp):>12} {os.path.relpath(fp, p)}")
else:
    print("   missing")

print("\n== work/genrank ==")
p = os.path.join(ROOT, "work", "genrank")
if os.path.isdir(p):
    for f in sorted(os.listdir(p)):
        fp = os.path.join(p, f)
        print(f"   {os.path.getsize(fp):>12} {f}" if os.path.isfile(fp) else f"   <dir> {f}")
else:
    print("   missing")

print("\n== work/graft ==")
p = os.path.join(ROOT, "work", "graft")
if os.path.isdir(p):
    for f in sorted(os.listdir(p)):
        fp = os.path.join(p, f)
        print(f"   {os.path.getsize(fp):>12} {f}" if os.path.isfile(fp) else f"   <dir> {f}")

print("\n== analysis/synth ==")
p = os.path.join(ROOT, "analysis", "synth")
for f in sorted(os.listdir(p)):
    print("   ", f)

print("\n== grep fiora/sim in notes ==")
import subprocess
