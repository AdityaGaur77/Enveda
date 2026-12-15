import sys
if len(sys.argv) > 2:
    p, n = sys.argv[1], int(sys.argv[2])
else:
    p = r'C:\Users\adity\.local\share\opencode\shell\ef90a5c6a28983a94b53077d2b47fb1bbd4aebbc\sh_253548c62001ZaCVd54Cab1TJk.out'
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
keep = [l.rstrip() for l in open(p, encoding='utf-8', errors='ignore')]
print(f'[{len(keep)} lines]')
for line in keep[-n:]:
    print(line)
