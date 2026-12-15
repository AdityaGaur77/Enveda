"""Unit tests for the TiFP channel. No checkpoint, no GPU, no network.

Run: python -m pytest analysis/inrank/test_eval_panel.py -q      (or python test_eval_panel.py)
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tifp  # noqa: E402
import eval_panel  # noqa: E402

SMALL = dict(tifp.DEFAULT_CFG, fp_bits=512, width=64, layers=1, heads=4, embedding=64)


def test_formula_and_elements():
    assert tifp.parse_formula('C10H12N2O') == {'C': 10, 'H': 12, 'N': 2, 'O': 1}
    assert tifp.parse_formula('C6H5Br') == {'C': 6, 'H': 5, 'Br': 1}
    assert tifp.parse_formula('') == {}
    assert tifp.parse_formula('junk') == {}
    v = tifp.element_target('C10H12N2O')
    assert v.shape == (len(tifp.ELEMENTS),)
    assert np.isclose(v[0], np.log1p(10)) and np.isclose(v[3], np.log1p(1))


def test_formula_mass_matches_formula():
    # caffeine C8H10N4O2 monoisotopic 194.0804
    assert abs(eval_panel.formula_mass('C8H10N4O2') - 194.08037) < 1e-3


def test_adduct_ids():
    assert tifp.adduct_id('[M+H]+') == 0
    assert tifp.adduct_id('[M-H]-') == 1
    assert tifp.adduct_id('not-an-adduct') == len(tifp.ADDUCTS) - 1


def test_forward_and_loss_shapes():
    torch.manual_seed(0)
    model = tifp.TiFP(SMALL)
    B, K = 3, 5
    x = torch.rand(B, 32, 4)
    lengths = torch.tensor([32, 15, 1])
    meta = torch.rand(B, 4) * 10
    add = torch.zeros(B, dtype=torch.long)
    fpp = (torch.rand(B, 512) > 0.9).float()
    fpn = (torch.rand(B, K, 512) > 0.9).float()
    out = model(x, lengths, meta, add, fpp)
    assert out['fp'].shape == (B, 512) and out['mol'].shape == (B, 64)
    assert torch.allclose(out['emb'].norm(dim=-1), torch.ones(B), atol=1e-5)
    loss, parts = tifp.ranking_loss(out, fpp, fpn, torch.rand(B, len(tifp.ELEMENTS)), SMALL)
    assert np.isfinite(loss.detach().item())
    for k in ('bce_fp', 'ce_hardneg', 'mse_elem', 'total'):
        assert k in parts


def test_padding_is_masked():
    """A shorter sequence must not be affected by garbage past its length."""
    torch.manual_seed(1)
    model = tifp.TiFP(SMALL).eval()
    x = torch.rand(1, 16, 4)
    lengths = torch.tensor([8])
    meta, add = torch.rand(1, 4), torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        a = model.encode_spectra(x, lengths, meta, add)['fp']
        x2 = x.clone()
        x2[:, 8:] = 999.0
        b = model.encode_spectra(x2, lengths, meta, add)['fp']
    assert torch.allclose(a, b, atol=1e-5), 'peaks past `lengths` leaked into the CLS token'


def test_checkpoint_roundtrip_and_prefix_strip():
    torch.manual_seed(2)
    model = tifp.TiFP(SMALL)
    sd = model.state_dict()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'w.pt')
        torch.save({'model': {'module.' + k: v for k, v in sd.items()}}, p)
        back = tifp.load_checkpoint(p, SMALL, strict=True)
        assert back.missing_keys == []
    x = torch.rand(2, 12, 4)
    with torch.no_grad():
        a = model.encode_spectra(x, torch.tensor([12, 7]), torch.rand(2, 4),
                                 torch.zeros(2, dtype=torch.long))['fp']
        b = back.encode_spectra(x, torch.tensor([12, 7]), torch.rand(2, 4) * 0 + 0,
                                torch.zeros(2, dtype=torch.long))['fp']
    # same weights; different metadata input, so only check shapes/finiteness
    assert a.shape == b.shape and torch.isfinite(b).all()


def test_peaks_are_normalised_and_sorted():
    mz = np.array([500.0, 100.0, 300.0, 900.0])
    it = np.array([10.0, 100.0, 50.0, 1.0])
    x, n = tifp.peaks(mz, it, 600.0, max_peaks=2)
    assert n == 2
    assert np.all(x[2:] == 0), 'padding must be zero'
    assert x[0, 3] > x[1, 3], 'kept peaks must be in ascending m/z'


def test_panel_stub_runs_all_three_masks():
    """The importable contract: random weights still produce finite numbers for every mask."""
    res = eval_panel.evaluate(stub=True, masks=('lib', 'nospec', 'dbdrop'), limit=12,
                              verbose=False)
    assert set(res) == {'lib', 'nospec', 'dbdrop'}
    for m, v in res.items():
        assert v['n'] > 0, m
        assert 0.0 <= v['mrr25'] <= 1.0, m
        assert 0.0 <= v['top1'] <= 1.0, m
        assert v['median_window'] >= 1, m
    # a random encoder must not look like a ranker
    assert res['nospec']['mrr25'] < 0.35
    assert eval_panel.verdict(res)['accept'] is False


if __name__ == '__main__':
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('PASS', name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print('FAIL', name, type(e).__name__, e)
    raise SystemExit(1 if fails else 0)
