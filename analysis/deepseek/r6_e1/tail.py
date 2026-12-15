import sys
p = r'C:\Users\adity\.local\share\opencode\shell\ef90a5c6a28983a94b53077d2b47fb1bbd4aebbc\sh_2532cdd25001aAFTSdcl8Nq310.out'
n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
keep = []
for line in open(p, encoding='utf-8', errors='ignore'):
    if 'kekulize' in line or 'Tautomer' in line:
        continue
    keep.append(line.rstrip())
print(f'[{len(keep)} non-warning lines]')
for line in keep[-n:]:
    print(line)
