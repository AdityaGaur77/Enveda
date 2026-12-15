lines = open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r14_plant.md', encoding='utf-8').read().splitlines()
print('lines', len(lines), 'first', repr(lines[0]))
bad = [i + 1 for i, l in enumerate(lines) if 'TBD' in l or 'TODO' in l]
print('placeholders', bad)
