from pathlib import Path

text = Path('analysis/deepseek/r5_ideas_w_seaglass.md').read_text(encoding='utf-8')
print('words', len(text.split()))
print('lines', len(text.splitlines()))
print('line1', text.splitlines()[0])
print('has defaults', 'Defaults rejected' in text)
