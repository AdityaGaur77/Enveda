import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\.local\share\opencode\shell\ef90a5c6a28983a94b53077d2b47fb1bbd4aebbc\sh_22a09612e001eFyR18nCjQD0cU.out'
txt = open(p, encoding='utf-8', errors='replace').read()
a = int(sys.argv[1]); b = int(sys.argv[2])
print(txt[a:b])
print(f"\n[total {len(txt)} chars]")
