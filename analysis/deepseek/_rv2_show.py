from pathlib import Path
s = (Path(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\vt2_review\p514_gpu_vt2_decoded.py')
     .read_text(encoding='utf-8'))
i = s.find("if 'nfp' in d")
print(s[i - 900:i + 1600])
