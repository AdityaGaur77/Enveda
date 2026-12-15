import platform
import subprocess

print(platform.processor())
print(platform.platform())
out = subprocess.run(["powershell", "-NoProfile", "-Command",
                      "(Get-CimInstance Win32_Processor).Name + ' | ' + (Get-CimInstance Win32_Processor).MaxClockSpeed"],
                     capture_output=True, text=True)
print(out.stdout.strip() or out.stderr.strip())
