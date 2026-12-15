"""Run the whole veto stack after the dumps land, and tee to one log the report quotes."""
import io
import runpy
import sys
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
log = []


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for f in self.streams:
            f.write(s)

    def flush(self):
        for f in self.streams:
            f.flush()


buf = io.StringIO()
old = sys.stdout
sys.stdout = Tee(old, buf)
try:
    for mod in ("an_veto_eval.py", "an_veto_diag.py", "an_veto_board.py"):
        print(f"\n\n########## {mod} ##########")
        runpy.run_path(str(W / mod), run_name="__main__")
finally:
    sys.stdout = old
    (W / "work" / "an_veto_run.log").write_text(buf.getvalue(), encoding="utf-8")
    print("log lines", buf.getvalue().count("\n"))
