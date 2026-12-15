import subprocess
out = subprocess.run(["tasklist", "/fi", "imagename eq python.exe"], capture_output=True, text=True)
print(out.stdout)
