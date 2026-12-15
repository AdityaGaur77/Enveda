"""Self-contained model & feature kit for V4-TimsClean (shared between colab2 training & Kaggle inference).

Built from the 2026-11-27 e085..e089 forensic root-cause autopsy:
  1. ZERO n_peaks / neutral_m meta shortcuts: ONLY 4 clean meta features [prec/1000, ce/100, ce_known, pol],
     matching v1/v80/x1full's zero-shortcut invariant.
  2. 24-adduct canonical vocabulary (recovers [M+CH2O2-H]-, [M-H2O+H]+, [2M+H]+, [M+C2H4O2-H]- etc.).
  3. V4SpecTimsClean: Lean 4L/256d (~4.1M params) Peak Transformer + sparse 2048-bit tautomer-canonical
     Morgan R2 Molecule Tower -> identical sparse neural_fp scale (std ~0.015) as v1/v80/x1full!
  4. V4GraphTimsClean: Lean 4L/256d (~6.5M params) Pure 2D Bond-Aware GNN + Peak Transformer + Bidirectional
     Peak<->Atom MaxSim (zero n_peaks shortcut, anti-memorization regularization).
"""
from __future__ import annotations

import ast
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ADDUCTS_V4 = [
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
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+H2O+H]+": "[M+H]+",
}

_ADDUCT_TO_IX = {a: i + 1 for i, a in enumerate(ADDUCTS_V4)}

FP_BITS_V4 = 2048
MAX_GRAPH_ATOMS = 96
# Exact 100% match to mol_graphs_715k.npz (spec2graph_kit schema)
ELEM_MAP = {
    6: 1, 7: 2, 8: 3, 16: 4, 9: 5, 15: 6, 17: 7, 35: 8, 53: 9,
    5: 10, 14: 11, 34: 12, 11: 13, 19: 13, 12: 13, 20: 13,
}
ATOM_CAT_DIMS = [15, 7, 5, 6, 5, 64, 7, 5]
EDGE_CAT_DIM = 16


def canonical_adduct(adduct: str) -> str:
    s = str(adduct or "").strip()
    return ADDUCT_ALIAS.get(s, s)


def adduct_to_index(adduct: str) -> int:
    return _ADDUCT_TO_IX.get(canonical_adduct(adduct), 0)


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


def build_peak_tensor_v4(mz: np.ndarray, it: np.ndarray, prec: float, max_peaks: int = 96):
    """Exact 4-channel peak tensor matching SpectrumCandidateModel (v1/v80/x1full)."""
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return np.zeros((max_peaks, 4), np.float32), 0
    if len(mz) > max_peaks:
        ix = np.argsort(-it, kind="stable")[:max_peaks]
        mz, it = mz[ix], it[ix]
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    it = it / max(float(it.max()), 1e-12)
    n = len(mz)
    out = np.zeros((max_peaks, 4), np.float32)
    out[:n, 0] = mz * 1e-3
    out[:n, 1] = np.sqrt(it)
    out[:n, 2] = np.log1p(100.0 * it) / math.log(101.0)
    out[:n, 3] = (float(prec) - mz) * 1e-3
    return out, n


def build_meta_v4(prec: float, ce_ev: float, ce_known: float, pol: float) -> np.ndarray:
    """Strictly 4 clean meta features — ZERO n_peaks / neutral_m shortcut!"""
    return np.array(
        [
            float(prec) * 1e-3,
            float(np.clip(ce_ev, 0.0, 500.0)) * 1e-2,
            float(ce_known),
            float(pol),
        ],
        dtype=np.float32,
    )


class V4SpecTimsClean(nn.Module):
    """Lean 4L/256d SpectrumCandidateModel++ (~4.1M params, 24 adducts, 4 clean meta, sparse 2048-bit taut-R2)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 256))
        emb = int(cfg.get("embedding", 256))
        fp_bits = int(cfg.get("fp_bits", FP_BITS_V4))
        n_adducts = int(cfg.get("n_adducts", len(ADDUCTS_V4) + 1))
        n_freq = int(cfg.get("n_freq", 10))
        dropout = float(cfg.get("dropout", 0.15))

        self.register_buffer("freq", (2.0 ** torch.arange(n_freq, dtype=torch.float32)))
        in_peak_dim = 4 + 4 * n_freq
        self.peak_in = nn.Sequential(
            nn.Linear(in_peak_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.meta_in = nn.Sequential(
            nn.Linear(4, d),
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
            layer, num_layers=int(cfg.get("layers", 4)), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d)
        self.attn_pool = nn.Linear(d, 1)
        self.pool_merge = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.spec_proj = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, fp_bits)

        mh = int(cfg.get("mol_hidden", 512))
        self.molecule = nn.Sequential(
            nn.Linear(fp_bits, mh),
            nn.LayerNorm(mh),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mh, emb),
        )

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * math.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], dim=-1)
        tokens = self.peak_in(p)
        cls = self.cls_tok.expand(x.shape[0], -1, -1) + self.meta_in(meta).unsqueeze(1) + self.adduct_emb(adduct).unsqueeze(1)
        tokens = torch.cat([cls, tokens], dim=1)
        pad_mask = torch.arange(x.shape[1] + 1, device=x.device).unsqueeze(0) > lengths.unsqueeze(1)
        h_all = self.norm(self.transformer(tokens, src_key_padding_mask=pad_mask))
        h_cls = h_all[:, 0]
        h_peaks = h_all[:, 1:]
        peak_pad = pad_mask[:, 1:]
        logits = self.attn_pool(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4)
        w = torch.softmax(logits, dim=-1)
        has_peaks = (lengths > 0).float().unsqueeze(-1)
        h_pool = torch.bmm(w.unsqueeze(1), h_peaks).squeeze(1) * has_peaks
        h = self.pool_merge(torch.cat([h_cls, h_pool], dim=-1))
        return F.normalize(self.spec_proj(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp: torch.Tensor):
        return F.normalize(self.molecule(fp), dim=-1)


# ── Lean Pure 2D Molecular Graph Tower (V4GraphTimsClean) ──
def smiles_to_graph(smiles: str, max_atoms: int = MAX_GRAPH_ATOMS):
    from rdkit import Chem

    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    n_atoms = m.GetNumAtoms()
    if n_atoms <= 0:
        return None
    v = min(n_atoms, max_atoms)
    ri = m.GetRingInfo()
    ring_bits = np.zeros(v, dtype=np.uint8)
    for r in ri.AtomRings():
        sz = len(r)
        bit = 4 if sz <= 4 else (8 if sz == 5 else (16 if sz == 6 else 32))
        for idx in r:
            if idx < v:
                ring_bits[idx] |= bit

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 1,
        Chem.rdchem.HybridizationType.SP2: 2,
        Chem.rdchem.HybridizationType.SP3: 3,
        Chem.rdchem.HybridizationType.SP3D: 4,
        Chem.rdchem.HybridizationType.SP3D2: 5,
    }
    bond_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }

    af = np.zeros((v, 8), dtype=np.uint8)
    for i in range(v):
        at = m.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        af[i, 0] = ELEM_MAP.get(z, 14 if z > 0 else 0)
        af[i, 1] = min(int(at.GetTotalDegree()), 6)
        af[i, 2] = int(max(0, min(4, at.GetFormalCharge() + 2)))
        af[i, 3] = hyb_map.get(at.GetHybridization(), 0)
        af[i, 4] = min(int(at.GetTotalNumHs(includeNeighbors=True)), 4)
        rb = int(ring_bits[i])
        if at.GetIsAromatic():
            rb |= 1
        if at.IsInRing():
            rb |= 2
        af[i, 5] = rb
        af[i, 6] = min(int(at.GetTotalValence()), 6)
        n_het = 0
        for nb in at.GetNeighbors():
            if nb.GetAtomicNum() not in (1, 6):
                n_het += 1
        af[i, 7] = min(n_het, 4)

    srcs, dsts, efs = [], [], []
    for bd in m.GetBonds():
        u, w = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if u >= v or w >= v:
            continue
        ef = bond_map.get(bd.GetBondType(), 0)
        if bd.GetIsConjugated():
            ef |= 4
        if bd.IsInRing():
            ef |= 8
        srcs.extend((u, w))
        dsts.extend((w, u))
        efs.extend((ef, ef))

    if srcs:
        return (
            af,
            np.asarray(srcs, dtype=np.uint8),
            np.asarray(dsts, dtype=np.uint8),
            np.asarray(efs, dtype=np.uint8),
        )
    return (af, np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8))


def collate_graphs(graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], device: torch.device) -> dict:
    M = len(graphs)
    counts = [g[0].shape[0] for g in graphs]
    max_a = max(counts) if counts else 1
    tot_a = sum(counts)
    af = np.concatenate([g[0] for g in graphs], axis=0) if tot_a else np.zeros((1, 8), np.uint8)
    src_l, dst_l, ef_l = [], [], []
    mol_idx = np.empty(tot_a, dtype=np.int64)
    local_pos = np.empty(tot_a, dtype=np.int64)
    off = 0
    for mi, (a_f, es, ed, ef) in enumerate(graphs):
        n = a_f.shape[0]
        mol_idx[off : off + n] = mi
        local_pos[off : off + n] = np.arange(n, dtype=np.int64)
        if len(es):
            src_l.append(es.astype(np.int64) + off)
            dst_l.append(ed.astype(np.int64) + off)
            ef_l.append(ef.astype(np.int64))
        off += n
    src = np.concatenate(src_l) if src_l else np.zeros(0, np.int64)
    dst = np.concatenate(dst_l) if dst_l else np.zeros(0, np.int64)
    ef_arr = np.concatenate(ef_l) if ef_l else np.zeros(0, np.int64)
    return {
        "M": M,
        "max_a": max_a,
        "atom_feat": torch.from_numpy(af).to(device, dtype=torch.long, non_blocking=True),
        "edge_src": torch.from_numpy(src).to(device, dtype=torch.long, non_blocking=True),
        "edge_dst": torch.from_numpy(dst).to(device, dtype=torch.long, non_blocking=True),
        "edge_feat": torch.from_numpy(ef_arr).to(device, dtype=torch.long, non_blocking=True),
        "mol_idx": torch.from_numpy(mol_idx).to(device, dtype=torch.long, non_blocking=True),
        "local_pos": torch.from_numpy(local_pos).to(device, dtype=torch.long, non_blocking=True),
    }


class GINEBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.msg_lin = nn.Linear(d * 2, d)
        self.upd_mlp = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e_emb: torch.Tensor, edge_drop: float = 0.0):
        x = self.norm1(h)
        agg = torch.zeros_like(x)
        if src.numel() > 0:
            if self.training and edge_drop > 0.0:
                keep = torch.rand(src.shape[0], device=src.device) >= edge_drop
                src_u, dst_u, e_u = src[keep], dst[keep], e_emb[keep]
            else:
                src_u, dst_u, e_u = src, dst, e_emb
            if src_u.numel() > 0:
                m = F.gelu(self.msg_lin(torch.cat([x[src_u], e_u], dim=-1)))
                agg.index_add_(0, dst_u, m.to(agg.dtype))
        h = h + self.drop(self.upd_mlp(torch.cat([x, agg], dim=-1)))
        h = h + self.drop(self.ffn(self.norm2(h)))
        return h


class V4GraphTimsClean(nn.Module):
    """Lean 4L/256d Pure 2D GNN + 4L/256d Peak Transformer + Bidir MaxSim (~6.5M params, ZERO n_peaks shortcut!)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 256))
        emb = int(cfg.get("embedding", 256))
        tok_d = int(cfg.get("token_dim", 96))
        g_d = int(cfg.get("g_dim", 224))
        g_layers = int(cfg.get("g_layers", 4))
        n_adducts = int(cfg.get("n_adducts", len(ADDUCTS_V4) + 1))
        n_freq = int(cfg.get("n_freq", 10))
        dropout = float(cfg.get("dropout", 0.15))
        g_drop = float(cfg.get("g_dropout", 0.15))
        aux_fp_bits = int(cfg.get("aux_fp_bits", FP_BITS_V4))

        self.register_buffer("freq", (2.0 ** torch.arange(n_freq, dtype=torch.float32)))
        in_peak_dim = 4 + 4 * n_freq
        self.peak_in = nn.Sequential(
            nn.Linear(in_peak_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.meta_in = nn.Sequential(
            nn.Linear(4, d),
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
            layer, num_layers=int(cfg.get("layers", 4)), enable_nested_tensor=False
        )
        self.s_norm = nn.LayerNorm(d)
        self.s_attn_pool = nn.Linear(d, 1)
        self.s_pool_merge = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.spec_glob = nn.Linear(d, emb)
        self.peak_tok_proj = nn.Linear(d, tok_d)
        self.peak_tok_weight = nn.Linear(d, 1)
        self.aux_fp_head = nn.Linear(d, aux_fp_bits)

        self.atom_embs = nn.ModuleList([nn.Embedding(dim, g_d) for dim in ATOM_CAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(g_d)
        self.edge_emb = nn.Embedding(EDGE_CAT_DIM, g_d)
        self.gnn_blocks = nn.ModuleList([GINEBlock(g_d, dropout=g_drop) for _ in range(g_layers)])
        self.g_norm = nn.LayerNorm(g_d)
        self.g_attn_pool = nn.Linear(g_d, 1)
        self.g_glob_proj = nn.Sequential(
            nn.Linear(g_d * 2, g_d),
            nn.LayerNorm(g_d),
            nn.GELU(),
            nn.Dropout(g_drop),
            nn.Linear(g_d, emb),
        )
        self.atom_tok_proj = nn.Linear(g_d, tok_d)
        self.atom_tok_weight = nn.Linear(g_d, 1)

        self.log_beta_p2a = nn.Parameter(torch.tensor(math.log(3.5), dtype=torch.float32))
        self.log_beta_a2p = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * math.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], dim=-1)
        tokens = self.peak_in(p)
        cls = self.cls_tok.expand(x.shape[0], -1, -1) + self.meta_in(meta).unsqueeze(1) + self.adduct_emb(adduct).unsqueeze(1)
        tokens = torch.cat([cls, tokens], dim=1)
        pad_mask = torch.arange(x.shape[1] + 1, device=x.device).unsqueeze(0) > lengths.unsqueeze(1)
        h_all = self.s_norm(self.transformer(tokens, src_key_padding_mask=pad_mask))
        h_cls = h_all[:, 0]
        h_peaks = h_all[:, 1:]
        peak_pad = pad_mask[:, 1:]
        peak_valid = ~peak_pad

        pl = self.s_attn_pool(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4)
        pw_glob = torch.softmax(pl, dim=-1)
        has_p = (lengths > 0).float().unsqueeze(-1)
        h_pool = torch.bmm(pw_glob.unsqueeze(1), h_peaks).squeeze(1) * has_p
        h_s = self.s_pool_merge(torch.cat([h_cls, h_pool], dim=-1))

        z_glob = F.normalize(self.spec_glob(h_s), dim=-1)
        p_tok = F.normalize(self.peak_tok_proj(h_peaks), dim=-1)
        p_w = torch.softmax(self.peak_tok_weight(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4), dim=-1)
        aux_fp = self.aux_fp_head(h_s)
        return z_glob, p_tok, p_w, peak_valid, aux_fp

    def encode_graphs(self, gbatch: dict, edge_drop: float = 0.0):
        af = gbatch["atom_feat"]
        h = self.atom_embs[0](af[:, 0])
        for ci in range(1, len(ATOM_CAT_DIMS)):
            h = h + self.atom_embs[ci](af[:, ci])
        h = self.atom_in_norm(h)
        e_emb = self.edge_emb(gbatch["edge_feat"]) if gbatch["edge_feat"].numel() > 0 else h.new_zeros((0, h.shape[-1]))
        src, dst = gbatch["edge_src"], gbatch["edge_dst"]
        for blk in self.gnn_blocks:
            h = blk(h, src, dst, e_emb, edge_drop=edge_drop)
        h = self.g_norm(h)

        M, max_a = gbatch["M"], gbatch["max_a"]
        mol_idx, local_pos = gbatch["mol_idx"], gbatch["local_pos"]
        h_pad = h.new_zeros((M, max_a, h.shape[-1]))
        h_pad[mol_idx, local_pos] = h
        a_mask = torch.zeros((M, max_a), dtype=torch.bool, device=h.device)
        a_mask[mol_idx, local_pos] = True
        a_pad = ~a_mask

        g_logits = self.g_attn_pool(h_pad).squeeze(-1).masked_fill(a_pad, -1e4)
        g_w = torch.softmax(g_logits, dim=-1)
        h_attn = torch.bmm(g_w.unsqueeze(1), h_pad).squeeze(1)
        denom = a_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        h_mean = (h_pad * a_mask.unsqueeze(-1).float()).sum(dim=1) / denom
        g_glob = F.normalize(self.g_glob_proj(torch.cat([h_attn, h_mean], dim=-1)), dim=-1)

        a_tok = F.normalize(self.atom_tok_proj(h_pad), dim=-1)
        a_w = torch.softmax(self.atom_tok_weight(h_pad).squeeze(-1).masked_fill(a_pad, -1e4), dim=-1)
        return g_glob, a_tok, a_w, a_mask

    def maxsim_pair_scores(self, p_tok, p_w, p_valid, cand_a_tok, cand_a_w, cand_a_mask):
        sim = torch.einsum("bpd,bcad->bcpa", p_tok.float(), cand_a_tok.float())
        sim_p2a = sim.masked_fill(~cand_a_mask.unsqueeze(2), -2.0)
        max_p2a = sim_p2a.max(dim=-1).values
        s_p2a = (max_p2a * p_w.float().unsqueeze(1)).sum(dim=-1)

        sim_a2p = sim.masked_fill(~p_valid.unsqueeze(1).unsqueeze(-1), -2.0)
        max_a2p = sim_a2p.max(dim=2).values
        s_a2p = (max_a2p * cand_a_w.float()).sum(dim=-1)

        bp = self.log_beta_p2a.exp().clamp(0.1, 15.0)
        ba = self.log_beta_a2p.exp().clamp(0.1, 15.0)
        return bp * s_p2a + ba * s_a2p
