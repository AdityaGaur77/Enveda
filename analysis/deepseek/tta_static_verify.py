"""Small final consistency checks; writes nothing."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "kaggle/p500/tta_cell.py",
    "analysis/deepseek/tta_offline.py",
    "analysis/deepseek/test_tta_cell.py",
    "analysis/deepseek/tta_notebook_recon.py",
    "analysis/deepseek/tta_data_recon.py",
    "analysis/deepseek/tta_timing_recon.py",
):
    ast.parse((ROOT / relative).read_text(encoding="utf-8"), filename=relative)
    print("AST OK", relative)
cell = (ROOT / "kaggle/p500/tta_cell.py").read_text(encoding="utf-8")
for required in ("commit dry run: submission.csv untouched", "tta_audit.json", "print('[tta] ",
                 "submission_pre_tta.csv", "except Exception as exc:", "frozen baseline_rank 1"):
    assert required in cell, required
result = json.loads((ROOT / "analysis/deepseek/tta_offline_results.json").read_text(encoding="utf-8"))
assert result["n_pseudo"] == 5 and result["n_rest"] == 13
assert result["full_panel_descriptive_only"]["n_library_sure"] == 64
assert result["full_panel_descriptive_only"]["n_rest"] == 186
assert result["full_panel_descriptive_only"]["pseudo_label_correct"] == 62
assert result["fixes_vs_unadapted"] == result["breaks_vs_unadapted"] == 0
assert result["delta_adapted_minus_unadapted"] == 0.0
assert result["delta_ci95"] == [0.0, 0.0]
assert (ROOT / "analysis/deepseek/tta_feasibility.md").is_file()
print("RESULT/REPORT OK")
