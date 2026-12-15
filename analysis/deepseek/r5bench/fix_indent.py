p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5bench\score_jnliang.py'
src = open(p, encoding='utf-8').read()
marker = "    tm = {}\n    with torch.inference_mode():\n"
i = src.index(marker) + len(marker)
j = src.index("\ndef main():", i)
body = src[i:j]
# the body lines after the marker are currently at function level (4-space). Indent all non-empty lines by 4.
body_ind = "\n".join(("    " + ln if ln.strip() else ln) for ln in body.split("\n"))
out = src[:i] + body_ind + src[j:]
open(p, 'w', encoding='utf-8').write(out)
import ast
ast.parse(out)
print('indented + parses OK')
