"""TiFP: timsTOF spectrum -> molecular-fingerprint scorer.

Shared model + featurisation used by ``train_smoke.py`` and ``eval_panel.py``.

Design = the srinath2495 tower (``ds_timstof/model.py``, byte-compatible state dicts) plus an
element-count head borrowed from the ahmedberatozer FPNet (``ds_code/casmi/fpnet.py``), so that
the encoder is forced to commit to a composition and not only to a mass-defect pattern.

Nothing here is NIST-derived. Inputs are the competition ``train.parquet`` and RDKit Morgan
fingerprints of structures that appear in it.

Torch only + numpy; no GPU required (runs on CPU at smoke scale).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Same 17-slot adduct vocabulary as ds_timstof/model_architecture.py so that the published
# srinath2495 checkpoints load without remapping.
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+CH2O2-H]-', '[M+NH4]+', '[M+K]+', '[M+Cl]-',
           '[M-H2O+H]+', '[M-2H2O+H]+', '[M]+', '[M]-', '[2M+H]+', '[2M-H]-', '[M+CH3OH+H]+',
           '[M+FA-H]+', '[M+Ac-H]-', 'unknown']
# '[M+FA-H]+' does not exist in reality; ds_timstof lists '[M+FA-H]-' twice (slot 14 is dead in
# their encoder). We keep the slot so the checkpoint loads, and count it as unknown.
ELEMENTS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']

DEFAULT_CFG = dict(
    fp_bits=2048, max_peaks=96, width=256, heads=8, layers=4, embedding=256, dropout=0.1,
    temperature=0.08, aux_weight=0.5, elem_weight=0.1, n_elem=len(ELEMENTS), use_elem_head=True,
)


def adduct_id(adduct: str) -> int:
    try:
        return ADDUCTS.index(str(adduct))
    except ValueError:
        return len(ADDUCTS) - 1


# ------------------------------------------------------------------ featurisation
def array_value(x) -> np.ndarray:
    """train.parquet stores peak arrays as numpy arrays; tolerate lists/strings too."""
    if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=np.float32).reshape(-1)
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float32).reshape(-1)
    return np.zeros(0, np.float32)


def peaks(mzs, intensities, precursor, max_peaks: int = 96):
    """(max_peaks, 4) float32 + valid length. Mirrors ds_timstof/features.py:peaks."""
    mz, it = array_value(mzs), array_value(intensities)
    if len(mz) != len(it):
        return np.zeros((max_peaks, 4), np.float32), 0
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return np.zeros((max_peaks, 4), np.float32), 0
    ix = np.argsort(-it, kind='stable')[:max_peaks]
    ix = ix[np.argsort(mz[ix], kind='stable')]
    mz, it = mz[ix], it[ix]
    it = it / it.max()
    out = np.zeros((max_peaks, 4), np.float32)
    out[:len(mz)] = np.stack([mz / 1000.0,
                              np.sqrt(it),
                              np.log1p(100.0 * it) / np.log(101.0),
                              (float(precursor) - mz) / 1000.0], 1)
    return out, len(mz)


def metadata(precursor, adduct, mode, ce) -> np.ndarray:
    """4 scalars, same convention as ds_timstof/features.py:metadata."""
    try:
        a = array_value(ce)
        a = a[np.isfinite(a)]
        ev = float(a.mean()) if len(a) else 0.0
        known = float(len(a) > 0)
    except (ValueError, TypeError):
        ev, known = 0.0, 0.0
    m = str(mode).lower()
    if m in ('positive', 'pos', '1', '+'):
        pol = 1.0
    elif m in ('negative', 'neg', '-1', '-'):
        pol = -1.0
    else:
        d = str(adduct)
        pol = 1.0 if d.endswith('+') else (-1.0 if d.endswith('-') else 0.0)
    return np.array([float(precursor) / 1000.0, np.clip(ev, 0, 500) / 100.0, known, pol], np.float32)


# ------------------------------------------------------------------ model
class TiFP(nn.Module):
    """Spectrum encoder (peaks + metadata + adduct -> CLS) with an FP head and an element head."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.cfg = cfg
        d = cfg['width']
        self.register_buffer('freq', 2. ** torch.arange(10).float())
        self.peak = nn.Linear(44, d)
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(len(ADDUCTS), d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, cfg['heads'], d * 4, cfg['dropout'],
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg['layers'], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, cfg['embedding'])
        self.fp_head = nn.Linear(d, cfg['fp_bits'])
        self.use_elem_head = cfg['use_elem_head']
        if self.use_elem_head:
            self.elem_head = nn.Linear(d, cfg['n_elem'])
        self.molecule = nn.Sequential(
            nn.Linear(cfg['fp_bits'], 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(cfg['dropout']), nn.Linear(512, cfg['embedding']),
        )

    # -- towers
    def encode_spectra(self, x, lengths, meta, adduct):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * math.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], -1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], 1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths.clamp(min=1)[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
        out = {'emb': F.normalize(self.spec_projection(h), dim=-1), 'fp': self.fp_head(h)}
        if self.use_elem_head:
            out['elem'] = self.elem_head(h)
        return out

    def encode_molecules(self, fp):
        return F.normalize(self.molecule(torch.log1p(fp.clamp(min=0.0))), dim=-1)

    def forward(self, x, lengths, meta, adduct, fp=None):
        s = self.encode_spectra(x, lengths, meta, adduct)
        if fp is None:
            return s
        s['mol'] = self.encode_molecules(fp)
        return s


# ------------------------------------------------------------------ loss
def ranking_loss(s, fp_pos, fp_neg, elem_target=None, cfg=None):
    """BCE on the true fingerprint + softmax CE over [true, *same-formula hard negatives] + element MSE.

    ``fp_pos``  (B, nbits) Morgan counts of the true structure.
    ``fp_neg``  (B, K, nbits) Morgan counts of K same-formula decoys for each query.
    Scores are f . z / sqrt(nbits), the same normalisation ahmedberatozer's FPNet uses, so the
    softmax is over comparable magnitudes regardless of nbits.
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    z = s['fp']
    fp_bin = (fp_pos > 0).float()
    bce = F.binary_cross_entropy_with_logits(z, fp_bin)
    nb = z.shape[1]
    pos_score = (z * fp_bin).sum(-1) / math.sqrt(nb)                       # (B,)
    neg_bin = (fp_neg > 0).float()                                        # (B,K,nb)
    neg_score = torch.einsum('bn,bkn->bk', z, neg_bin) / math.sqrt(nb)    # (B,K)
    logits = torch.cat([pos_score[:, None], neg_score], 1)                # (B,1+K)
    ce = F.cross_entropy(logits, torch.zeros(len(z), dtype=torch.long, device=z.device))
    total = bce + float(cfg['aux_weight']) * ce
    parts = {'bce_fp': float(bce.detach()), 'ce_hardneg': float(ce.detach()),
             'top1_hardneg': float((logits.argmax(1) == 0).float().mean())}
    if elem_target is not None and 'elem' in s:
        mse = F.mse_loss(s['elem'], elem_target)
        total = total + float(cfg['elem_weight']) * mse
        parts['mse_elem'] = float(mse.detach())
    parts['total'] = float(total.detach())
    return total, parts


# ------------------------------------------------------------------ checkpoint I/O
def strip_prefix(sd: dict) -> dict:
    """Accept raw state dicts, DataParallel 'module.' prefixes and {'model': ...} wrappers."""
    if isinstance(sd, dict) and 'model' in sd and isinstance(sd['model'], dict):
        sd = sd['model']
    return {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}


def load_checkpoint(path: str | None, cfg: dict | None = None, strict: bool = False):
    """Load a TiFP-compatible state dict, or build a random-weight model when path is None."""
    model = TiFP(cfg)
    if path:
        sd = strip_prefix(torch.load(path, map_location='cpu', weights_only=False))
        own = model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        missing = sorted(set(own) - set(keep))
        model.load_state_dict(keep, strict=False)
        model.missing_keys = missing
        if strict and missing:
            raise RuntimeError(f'unexpected/missing keys when loading {path}: {missing}')
    else:
        model.missing_keys = sorted(model.state_dict())
    model.eval()
    return model


_FORMULA_RE = __import__('re').compile(r'([A-Z][a-z]?)(\d*)')


def parse_formula(formula: str) -> dict:
    """'C10H12N2O' -> {'C':10,'H':12,'N':2,'O':1}. Empty dict on garbage."""
    import re
    if not isinstance(formula, str) or not formula:
        return {}
    f = re.sub(r'[\s+-]', '', formula)
    pos, out = 0, {}
    for m in re.finditer(r'([A-Z][a-z]?)(\d*)', f):
        if m.start() != pos:
            return {}
        pos = m.end()
        out[m.group(1)] = out.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
    return out if pos == len(f) else {}


def element_target(formula: str) -> np.ndarray:
    """log1p element counts in ELEMENTS order, from a Hill-formula string."""
    counts = parse_formula(formula)
    return np.log1p(np.array([counts.get(e, 0) for e in ELEMENTS], np.float32))
