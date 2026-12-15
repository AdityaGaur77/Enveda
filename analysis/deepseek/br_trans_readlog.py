import sys, os
p = r'C:\Users\adity\.local\share\opencode\shell\ef90a5c6a28983a94b53077d2b47fb1bbd4aebbc'
print('exists dir', os.path.isdir(p))
if os.path.isdir(p):
    for f in os.listdir(p):
        print(f, os.path.getsize(os.path.join(p, f)))
    for f in os.listdir(p):
        q = os.path.join(p, f)
        if f.endswith('.out'):
            txt = open(q, encoding='utf-8', errors='replace').read()
            print('----', f, len(txt))
            print(txt[-3000:])
