"""Exact Clopper-Pearson CIs for the fires-per-400 numbers used in the report."""
from scipy import stats


def cp(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


for k, n, tag in ((1, 400, 'deployed fire count, p524 hidden rerun'),
                  (3, 12, 'visible-12 fire count (artifact)'),
                  (1, 12, 'visible-12 depth<=5'),
                  (10, 400, 'E180X leader swaps, p531s audit')):
    lo, hi = cp(k, n)
    print(f'{tag}: {k}/{n} = {k/n:.4f}  per-400 [{400*lo:.0f}, {400*hi:.0f}]')
