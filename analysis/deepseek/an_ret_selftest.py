"""Validate the alternative similarity measures on synthetic spectra (self, shift, subset, scale)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import an_ret_candidates as c

a_mz = np.array([50.0, 100.0, 150.0, 200.0])
a_amp = np.array([0.5, 0.5, 0.5, 0.5])

print("self entropy", round(c.entropy_similarity(a_mz, a_amp, a_mz, a_amp), 4))
print("scale x3    ", round(c.entropy_similarity(a_mz, 3 * a_amp, a_mz, a_amp), 4))
print("shift 0.02  ", round(c.entropy_similarity(a_mz, a_amp, a_mz + 0.02, a_amp), 4))
print("subset(2/4) ", round(c.entropy_similarity(a_mz, a_amp, a_mz[:2], a_amp[:2]), 4))
print("disjoint    ", round(c.entropy_similarity(a_mz, a_amp, a_mz + 500, a_amp), 4))
print("one peak    ", round(c.entropy_similarity(np.array([100.0]), np.array([1.0]), a_mz, a_amp), 4))
print("self nl     ", round(c.neutral_loss_cosine(a_mz, a_amp, 250.0, a_mz, a_amp, 250.0), 4))
print("self jac    ", round(c.peak_overlap(a_mz, a_mz), 4), "half", round(c.peak_overlap(a_mz, a_mz[:2]), 4))
