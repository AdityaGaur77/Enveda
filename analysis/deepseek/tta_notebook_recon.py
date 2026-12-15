"""Print selected cells or keyword contexts from the pinned a511-nist notebook."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", type=int, action="append")
    parser.add_argument("--pattern", default=None)
    parser.add_argument("--context", type=int, default=3)
    parser.add_argument("--head", type=int, default=None)
    args = parser.parse_args()
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    indices = args.cell or list(range(len(cells)))
    for index in indices:
        source = "".join(cells[index]["source"])
        lines = source.splitlines()
        if args.head is not None:
            lines = lines[:args.head]
        print(f"===== CELL {index} ({cells[index]['cell_type']}, {len(lines)} lines) =====")
        if args.pattern is None:
            for number, line in enumerate(lines, 1):
                print(f"{number:5d}: {line}")
            continue
        regex = re.compile(args.pattern, re.IGNORECASE)
        selected = set()
        for number, line in enumerate(lines, 1):
            if regex.search(line):
                selected.update(range(max(1, number - args.context), min(len(lines), number + args.context) + 1))
        previous = 0
        for number in sorted(selected):
            if previous and number > previous + 1:
                print("     ...")
            print(f"{number:5d}: {lines[number - 1]}")
            previous = number


if __name__ == "__main__":
    main()
