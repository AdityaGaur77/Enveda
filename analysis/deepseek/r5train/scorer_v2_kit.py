"""Self-contained model & feature kit for Scorer-V2-Next (shared between colab2 training & Kaggle inference)."""
from __future__ import annotations

import ast
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ADDUCTS_V2 = [
    "[M+H]+",
    "[M-H]-",
    "[2M+Na]+",
    "[M+Na]+",
    "[2M+H]+",
    "[M+CH2O2-H]-",
    "[2M-H]-",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M]+",
    "[M+C2H4O2-H]-",
    "[M-2H2O+H]+",
    "[M+2H]2+",
    "[2M+Na-2H]-",
    "[2M+CH2O2-H]-",
    "[M-H2O]+",
    "[M-CH3]-",
    "[M-2H]-",
    "[M-2H]2-",
    "[M+Na-2H]-",
    "[M+H+Na]2+",
    "[M-H2O-H]-",
]

ADDUCT_ALIAS = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+H2O+H]+": "[M+H]+",
}

_ADDUCT_TO_IX = {a: i + 1 for i, a in enumerate(ADDUCTS_V2)}

# Exact (mult, delta) such that neutral_mass ≈ (precursor_mz * z - delta) / mult
_ADDUCT_MASS = {
    "[M+H]+": (1.0, 1.007276, 1.0),
    "[M-H]-": (1.0, -1.007276, 1.0),
    "[2M+Na]+": (2.0, 22.989218, 1.0),
    "[M+Na]+": (1.0, 22.989218, 1.0),
    "[2M+H]+": (2.0, 1.007276, 1.0),
    "[M+CH2O2-H]-": (1.0, 44.998201, 1.0),
    "[2M-H]-": (2.0, -1.007276, 1.0),
    "[M+NH4]+": (1.0, 18.033823, 1.0),
    "[M+Cl]-": (1.0, 34.969402, 1.0),
    "[M-H2O+H]+": (1.0, -17.003288, 1.0),
    "[M+K]+": (1.0, 38.963158, 1.0),
    "[M]+": (1.0, -0.000549, 1.0),
    "[M+C2H4O2-H]-": (1.0, 59.013851, 1.0),
    "[M-2H2O+H]+": (1.0, -35.013853, 1.0),
    "[M+2H]2+": (1.0, 2.014553, 2.0),
    "[2M+Na-2H]-": (2.0, 20.974665, 1.0),
    "[2M+CH2O2-H]-": (2.0, 44.998201, 1.0),
    "[M-H2O]+": (1.0, -18.011113, 1.0),
    "[M-CH3]-": (1.0, -15.022926, 1.0),
    "[M-2H]-": (1.0, -2.014553, 1.0),
    "[M-2H]2-": (1.0, -2.014553, 2.0),
    "[M+Na-2H]-": (1.0, 20.974665, 1.0),
    "[M+H+Na]2+": (1.0, 23.996494, 2.0),
    "[M-H2O-H]-": (1.0, -19.017841, 1.0),
}

FP_BITS_R2 = 2048
FP_BITS_R3 = 2048
FP_BITS_MACCS = 167
FP_BITS_TOTAL = FP_BITS_R2 + FP_BITS_R3 + FP_BITS_MACCS  # 4263
FP_PACKED_BYTES = (FP_BITS_TOTAL + 7) // 8  # 533


def canonical_adduct(adduct: str) -> str:
    s = str(adduct or "").strip()
    return ADDUCT_ALIAS.get(s, s)


def adduct_to_index(adduct: str) -> int:
    return _ADDUCT_TO_IX.get(canonical_adduct(adduct), 0)


def est_neutral_mass(precursor_mz: float, adduct: str, pol: float = 0.0) -> float:
    a = canonical_adduct(adduct)
    if a in _ADDUCT_MASS:
        mult, delta, z = _ADDUCT_MASS[a]
        return max(1.0, (float(precursor_mz) * z - delta) / mult)
    if pol > 0:
        return max(1.0, float(precursor_mz) - 1.007276)
    if pol < 0:
        return max(1.0, float(precursor_mz) + 1.007276)
    return max(1.0, float(precursor_mz))


def array_value(x) -> np.ndarray:
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except (ValueError, TypeError):
            try:
                x = ast.literal_eval(x)
            except (ValueError, SyntaxError):
                x = x.replace(",", " ").split()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def parse_ce(ce) -> tuple[float, float]:
    if ce is None:
        return 0.0, 0.0
    if isinstance(ce, (int, float, np.floating)):
        v = float(ce)
        return (v, 1.0) if np.isfinite(v) else (0.0, 0.0)
    try:
        a = array_value(ce)
        a = a[np.isfinite(a)]
        return (float(a.mean()), 1.0) if len(a) else (0.0, 0.0)
    except Exception:
        return 0.0, 0.0


def parse_pol(mode, adduct: str) -> float:
    m = str(mode or "").lower().strip()
    if m in ("positive", "pos", "1", "+"):
        return 1.0
    if m in ("negative", "neg", "-1", "-"):
        return -1.0
    a = str(adduct or "").strip()
    if a.endswith("+"):
        return 1.0
    if a.endswith("-"):
        return -1.0
    return 0.0


def build_peak_tensor(mz: np.ndarray, it: np.ndarray, prec: float, neutral_m: float, max_peaks: int = 96):
    """Build (max_peaks, 6) float32 peak tensor + valid length from already-cleaned or raw arrays."""
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return np.zeros((max_peaks, 6), np.float32), 0
    if len(mz) > max_peaks:
        ix = np.argpartition(-it, max_peaks)[:max_peaks]
        mz, it = mz[ix], it[ix]
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    it = it / max(float(it.max()), 1e-12)
    n = len(mz)
    out = np.zeros((max_peaks, 6), np.float32)
    inv_prec = 1.0 / max(float(prec), 1.0)
    out[:n, 0] = mz * 1e-3
    out[:n, 1] = np.sqrt(it)
    out[:n, 2] = np.log1p(100.0 * it) / math.log(101.0)
    out[:n, 3] = (float(prec) - mz) * 1e-3
    out[:n, 4] = (float(neutral_m) - mz) * 1e-3
    out[:n, 5] = np.clip(mz * inv_prec, 0.0, 2.0)
    return out, n


def build_meta_vec(prec: float, neutral_m: float, ce_ev: float, ce_known: float, pol: float, n_peaks: int) -> np.ndarray:
    return np.array(
        [
            float(prec) * 1e-3,
            float(neutral_m) * 1e-3,
            float(np.clip(ce_ev, 0.0, 500.0)) * 1e-2,
            float(ce_known),
            float(pol),
            math.log1p(max(0, int(n_peaks))) / 5.0,
        ],
        dtype=np.float32,
    )


def compute_multifp_packed(smiles: str, r2_gen=None, r3_gen=None, canonicalize_tautomer: bool = False):
    """Return packed uint8[533] = MorganR2(2048) + MorganR3(2048) + MACCS(167), or None if invalid."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    if canonicalize_tautomer:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    if r2_gen is None:
        r2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS_R2)
    if r3_gen is None:
        r3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP_BITS_R3)
    fp_r2 = r2_gen.GetFingerprintAsNumPy(mol)
    fp_r3 = r3_gen.GetFingerprintAsNumPy(mol)
    fp_maccs = np.zeros(FP_BITS_MACCS, dtype=np.uint8)
    bv = MACCSkeys.GenMACCSKeys(mol)
    on = list(bv.GetOnBits())
    if on:
        fp_maccs[on] = 1
    full = np.concatenate([fp_r2, fp_r3, fp_maccs])
    return np.packbits(full)


def unpack_multifp(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1)[..., :FP_BITS_TOTAL].astype(np.float32)


class ScorerV2Next(nn.Module):
    """6-layer 384-dim Pre-Norm Peak Transformer + Multi-FP (R2+R3+MACCS=4263) Molecule Tower."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 384))
        emb = int(cfg.get("embedding", 384))
        fp_bits = int(cfg.get("fp_bits", FP_BITS_TOTAL))
        n_adducts = int(cfg.get("n_adducts", len(ADDUCTS_V2) + 1))
        n_freq = int(cfg.get("n_freq", 12))
        dropout = float(cfg.get("dropout", 0.1))

        # Frequencies from 0.5 up to 1024 (multi-scale mass + fine mass-defect resolution)
        self.register_buffer("freq", (2.0 ** torch.arange(-1, n_freq - 1, dtype=torch.float32)))
        in_peak_dim = 6 + 4 * n_freq  # raw 6 + sin/cos on mz and (prec - mz)
        self.peak_in = nn.Sequential(
            nn.Linear(in_peak_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.meta_in = nn.Sequential(
            nn.Linear(6, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.adduct_emb = nn.Embedding(n_adducts, d)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls_tok, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=int(cfg.get("heads", 8)),
            dim_feedforward=d * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=int(cfg.get("layers", 6)), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d)

        # Attention pooling over peak tokens combined with CLS token
        self.attn_pool = nn.Linear(d, 1)
        self.pool_merge = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.spec_proj = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, fp_bits)

        # Residual Multi-FP Molecule Tower
        mh = int(cfg.get("mol_hidden", 1024))
        self.mol_in = nn.Sequential(
            nn.Linear(fp_bits, mh),
            nn.LayerNorm(mh),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mol_res = nn.Sequential(
            nn.Linear(mh, mh),
            nn.LayerNorm(mh),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mh, mh),
            nn.LayerNorm(mh),
        )
        self.mol_out = nn.Sequential(
            nn.GELU(),
            nn.Linear(mh, emb),
        )

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        # x: [B, P, 6]
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * math.pi  # [B, P, 2, n_freq]
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], dim=-1)
        tokens = self.peak_in(p)
        cls = self.cls_tok.expand(x.shape[0], -1, -1) + self.meta_in(meta).unsqueeze(1) + self.adduct_emb(adduct).unsqueeze(1)
        tokens = torch.cat([cls, tokens], dim=1)
        pad_mask = torch.arange(x.shape[1] + 1, device=x.device).unsqueeze(0) > lengths.unsqueeze(1)
        h_all = self.norm(self.transformer(tokens, src_key_padding_mask=pad_mask))
        h_cls = h_all[:, 0]

        # Masked attention pool over valid peaks
        h_peaks = h_all[:, 1:]
        peak_pad = pad_mask[:, 1:]
        logits = self.attn_pool(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4)
        w = torch.softmax(logits, dim=-1)
        # Guard against zero-peak edge case
        has_peaks = (lengths > 0).float().unsqueeze(-1)
        h_pool = torch.bmm(w.unsqueeze(1), h_peaks).squeeze(1) * has_peaks
        h = self.pool_merge(torch.cat([h_cls, h_pool], dim=-1))
        return F.normalize(self.spec_proj(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp: torch.Tensor):
        h = self.mol_in(fp)
        h = h + self.mol_res(h)
        return F.normalize(self.mol_out(h), dim=-1)
