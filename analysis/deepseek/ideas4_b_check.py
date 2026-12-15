from pathlib import Path

path = Path(__file__).with_name("ideas4_b_minimax.md")
text = path.read_text(encoding="utf-8")
lines = text.splitlines()
print("line1", repr(lines[0]))
print("words", len(text.split()))
print("lines", len(lines))
print("defaults_line", next((i + 1 for i, line in enumerate(lines) if line.startswith("## Defaults rejected")), None))
print("verdict_ok", lines[0] in {"IDEA", "NOTHING"})
print("under_450", len(text.split()) <= 450)
