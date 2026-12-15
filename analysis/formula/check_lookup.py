"""Import the cell and exercise the lookup helpers + the module self-checks (local dev only)."""
import sys
sys.path.insert(0, 'kaggle/p500')
import formula_cell as f

sg = f._ft_sig([100.0, 150.0, 200.0], [10.0, 20.0, 30.0], 200.0)
sg2 = f._ft_sig([100.0, 150.0, 300.0], [10.0, 20.0, 30.0], 300.0)
print('cos self', f._ft_cos(sg, sg), 'cos partial', round(f._ft_cos(sg, sg2), 4))
print('lookup', f._ft_lookup('A', 'iA', [('B', 'iB'), ('C', 'iC'), ('D', 'iD')],
                             [('x', 100.0, sg, ('k', 'x', 3, -1.0))],
                             {('iB', 'x'): [(100.0, ('k2', 'x', 4, -1.0), sg)],
                              ('iC', 'x'): [(100.0, ('k3', 'x', 5, -1.0), sg2)]}))
print('annotation skip (query row is the only row)', f._ft_lookup('A', 'iA', [('B', 'iB')],
      [('x', 100.0, sg, ('k', 'x', 3, -1.0))],
      {('iB', 'x'): [(100.0, ('k', 'x', 3, -1.0), sg)]}))
print('module import ok:', f._FT_MODE, f._FT_COMMIT_DRY)
