import hashlib, pathlib
a = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\ext\ahmedberatozer__casmi26-v3-models\code\casmi\derive.py")
b = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\ext\ahmedberatozer__casmi26-v4b-models\code\casmi\derive.py")
for p in (a, b):
    print(p.name, len(p.read_bytes()), hashlib.sha256(p.read_bytes()).hexdigest()[:16])
print("identical", a.read_bytes() == b.read_bytes())
