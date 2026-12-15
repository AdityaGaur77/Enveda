import os
p=r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\r10_pipe_sanval.json'
print(os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else 0)
