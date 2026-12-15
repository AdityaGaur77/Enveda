import sys

path = r"C:\Users\adity\Downloads\Enveda\HANDOFF.md"
ranges = [(1500, 1620), (1620, 1740), (1740, 1800), (2060, 2130), (2170, 2200), (2290, 2420)]
lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
for a, b in ranges:
    print(f"\n===== LINES {a}-{b} =====")
    for i in range(a - 1, min(b, len(lines))):
        print(f"{i+1}: {lines[i]}")
