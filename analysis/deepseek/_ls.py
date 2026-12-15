import os
p = 'ref_notebooks\\1208'
print('islink', os.path.islink(p))
print('isjunction', getattr(os.path, 'isjunction', lambda x: 'n/a')(p))
st = os.stat(p)
print('mode', oct(st.st_mode))
print('realpath', os.path.realpath(p))
try:
    print(os.listdir(p))
except Exception as e:
    print('ERR', e)
