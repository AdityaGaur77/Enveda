import subprocess

out = subprocess.run(["tasklist", "/fi", "imagename eq python.exe", "/fo", "csv"], capture_output=True, text=True)
print(out.stdout)
