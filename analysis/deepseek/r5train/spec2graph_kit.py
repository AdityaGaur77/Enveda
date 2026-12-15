"""Spec2Graph-V1: Pure-PyTorch 2D Bond-Aware GNN + Peak Transformer + Bidirectional Peak<->Atom Late Interaction.

Zero PyG/DGL dependencies — runs identically on colab2 L4 and Kaggle offline GPU.
Shared single source of truth for:
  - smiles_to_graph(): RDKit Mol -> compact uint8 atom/edge arrays (stereochem removed, max 96 atoms)
  - Spec2GraphV1:
      * 8L/384d Peak Transformer -> global z_spec (384d) + per-peak embeddings P_i (128d) + peak attention weights w_p
      * 6L/320d Edge-Gated Bond-Aware GNN (pure PyTorch index_add_) -> global g_mol (384d) + per-atom embeddings H_v (128d) + atom weights w_a
      * Score = cos(z_spec, g_mol) / temp + beta_p2a * Peak->Atom MaxSim + beta_a2p * Atom->Peak MaxSim
      * Auxiliary FP prediction head on z_spec (training regularizer only; inference uses 100% pure 2D graph!)
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch import nn
from torch.nn import functional as F

RDLogger.DisableLog("rdApp.*")

# Reuse exact spectrum/adduct/mass preprocessing from scorer_v2_kit
import scorer_v2_kit as v2kit

MAX_GRAPH_ATOMS = 96

ELEM_MAP = {
    6: 1,   # C
    7: 2,   # N
    8: 3,   # O
    16: 4,  # S
    9: 5,   # F
    15: 6,  # P
    17: 7,  # Cl
    35: 8,  # Br
    53: 9,  # I
    5: 10,  # B
    14: 11, # Si
    34: 12, # Se
    11: 13, # Na
    19: 13, # K
    12: 13, # Mg
    20: 13, # Ca
}

HYB_MAP = {
    Chem.rdchem.HybridizationType.SP: 1,
    Chem.rdchem.HybridizationType.SP2: 2,
    Chem.rdchem.HybridizationType.SP3: 3,
    Chem.rdchem.HybridizationType.SP3D: 4,
    Chem.rdchem.HybridizationType.SP3D2: 5,
}

BOND_MAP = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}


def smiles_to_graph(smiles: str, max_atoms: int = MAX_GRAPH_ATOMS):
    """Convert SMILES to compact uint8 atom_feat [V, 8], edge_src [E], edge_dst [E], edge_feat [E].

    Returns None if SMILES is invalid or has 0 heavy atoms.
    """
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    n_atoms = m.GetNumAtoms()
    if n_atoms <= 0:
        return None
    v = min(n_atoms, max_atoms)
    ri = m.GetRingInfo()
    atom_rings = ri.AtomRings()
    ring_bits = np.zeros(v, dtype=np.uint8)
    for r in atom_rings:
        sz = len(r)
        bit = 4 if sz <= 4 else (8 if sz == 5 else (16 if sz == 6 else 32))
        for idx in r:
            if idx < v:
                ring_bits[idx] |= bit

    af = np.zeros((v, 8), dtype=np.uint8)
    for i in range(v):
        at = m.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        af[i, 0] = ELEM_MAP.get(z, 14 if z > 0 else 0)
        af[i, 1] = min(int(at.GetTotalDegree()), 6)
        af[i, 2] = int(max(0, min(4, at.GetFormalCharge() + 2)))
        af[i, 3] = HYB_MAP.get(at.GetHybridization(), 0)
        af[i, 4] = min(int(at.GetTotalNumHs(includeNeighbors=True)), 4)
        rb = ring_bits[i]
        if at.GetIsAromatic():
            rb |= 1
        if at.IsInRing():
            rb |= 2
        af[i, 5] = rb
        af[i, 6] = min(int(at.GetTotalValence()), 6)
        n_het = 0
        for nb in at.GetNeighbors():
            nz = nb.GetAtomicNum()
            if nz not in (1, 6):
                n_het += 1
        af[i, 7] = min(n_het, 4)

    srcs, dsts, efs = [], [], []
    for bd in m.GetBonds():
        u = bd.GetBeginAtomIdx()
        w = bd.GetEndAtomIdx()
        if u >= v or w >= v:
            continue
        ef = BOND_MAP.get(bd.GetBondType(), 0)
        if bd.GetIsConjugated():
            ef |= 4
        if bd.IsInRing():
            ef |= 8
        srcs.append(u); dsts.append(w); efs.append(ef)
        srcs.append(w); dsts.append(u); efs.append(ef)

    if srcs:
        es = np.asarray(srcs, dtype=np.uint8)
        ed = np.asarray(dsts, dtype=np.uint8)
        ef_arr = np.asarray(efs, dtype=np.uint8)
    else:
        es = np.zeros(0, dtype=np.uint8)
        ed = np.zeros(0, dtype=np.uint8)
        ef_arr = np.zeros(0, dtype=np.uint8)
    return af, es, ed, ef_arr


def collate_graphs(graphs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], device: torch.device):
    """Pack a list of (atom_feat, edge_src, edge_dst, edge_feat) into flat PyTorch tensors + padded index map."""
    n_g = len(graphs)
    counts = [int(g[0].shape[0]) for g in graphs]
    v_max = max(1, max(counts))
    total_v = sum(counts)

    af_all = np.concatenate([g[0] for g in graphs], axis=0) if total_v > 0 else np.zeros((1, 8), dtype=np.uint8)
    es_list, ed_list, ef_list = [], [], []
    graph_idx = np.empty(total_v, dtype=np.int64)
    local_idx = np.empty(total_v, dtype=np.int64)
    offset = 0
    for gi, (af, es, ed, ef) in enumerate(graphs):
        nv = af.shape[0]
        graph_idx[offset : offset + nv] = gi
        local_idx[offset : offset + nv] = np.arange(nv, dtype=np.int64)
        if es.size > 0:
            es_list.append(es.astype(np.int64) + offset)
            ed_list.append(ed.astype(np.int64) + offset)
            ef_list.append(ef.astype(np.int64))
        offset += nv

    if es_list:
        edge_src = torch.from_numpy(np.concatenate(es_list)).to(device, non_blocking=True)
        edge_dst = torch.from_numpy(np.concatenate(ed_list)).to(device, non_blocking=True)
        edge_feat = torch.from_numpy(np.concatenate(ef_list)).to(device, non_blocking=True)
    else:
        edge_src = torch.zeros(0, dtype=torch.long, device=device)
        edge_dst = torch.zeros(0, dtype=torch.long, device=device)
        edge_feat = torch.zeros(0, dtype=torch.long, device=device)

    return {
        "atom_feat": torch.from_numpy(af_all).to(device, non_blocking=True),
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_feat": edge_feat,
        "graph_idx": torch.from_numpy(graph_idx).to(device, non_blocking=True),
        "local_idx": torch.from_numpy(local_idx).to(device, non_blocking=True),
        "num_graphs": n_g,
        "v_max": v_max,
    }


class EdgeGatedGNNLayer(nn.Module):
    """Pure-PyTorch Bond-Aware Edge-Gated MPNN layer with sum + degree-normalized mean aggregation."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.w_src = nn.Linear(dim, dim)
        self.w_dst = nn.Linear(dim, dim)
        self.w_edge = nn.Linear(dim, dim)
        self.w_gate = nn.Linear(dim, dim)
        self.w_upd = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, e_emb: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor, deg_inv_sqrt: torch.Tensor):
        x = self.norm1(h)
        if edge_src.numel() > 0:
            hs = self.w_src(x)[edge_src]
            hd = self.w_dst(x)[edge_dst]
            msg = F.silu(hs + self.w_edge(e_emb))
            gate = torch.sigmoid(self.w_gate(hs + hd + e_emb))
            m = msg * gate
            agg = torch.zeros_like(x)
            agg.index_add_(0, edge_dst, m.to(agg.dtype))
            agg_norm = agg * deg_inv_sqrt.unsqueeze(-1)
            upd = self.w_upd(torch.cat([x, agg_norm], dim=-1))
        else:
            upd = self.w_upd(torch.cat([x, torch.zeros_like(x)], dim=-1))
        h = h + self.drop(upd)
        h = h + self.ffn(self.norm2(h))
        return h


class MolGraphEncoder(nn.Module):
    def __init__(self, g_dim: int = 320, g_layers: int = 6, emb_dim: int = 384, token_dim: int = 128, dropout: float = 0.10):
        super().__init__()
        self.emb_elem = nn.Embedding(16, 48)
        self.emb_deg = nn.Embedding(8, 24)
        self.emb_chg = nn.Embedding(6, 16)
        self.emb_hyb = nn.Embedding(6, 24)
        self.emb_hs = nn.Embedding(6, 24)
        self.emb_val = nn.Embedding(8, 16)
        self.emb_het = nn.Embedding(6, 24)
        # 48+24+16+24+24+16+24 + 6 ring/arom bits = 182
        self.atom_in = nn.Sequential(
            nn.Linear(182, g_dim),
            nn.LayerNorm(g_dim),
            nn.GELU(),
        )
        self.edge_emb = nn.Embedding(16, g_dim)
        self.layers = nn.ModuleList([EdgeGatedGNNLayer(g_dim, dropout=dropout) for _ in range(g_layers)])
        self.out_norm = nn.LayerNorm(g_dim)

        # Per-atom projection for Peak<->Atom MaxSim
        self.atom_tok_proj = nn.Linear(g_dim, token_dim)
        self.atom_weight_head = nn.Linear(g_dim, 1)

        # Multi-head attention readout (4 heads) + mean + max -> global mol vector
        self.n_readout = 4
        self.readout_gate = nn.Linear(g_dim, self.n_readout)
        self.global_head = nn.Sequential(
            nn.Linear(g_dim * (self.n_readout + 2), g_dim * 2),
            nn.LayerNorm(g_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(g_dim * 2, emb_dim),
        )

    def forward(self, gbatch: dict, edge_drop: float = 0.0):
        af = gbatch["atom_feat"]  # uint8 [V_tot, 8]
        v_tot = af.shape[0]
        n_g = int(gbatch["num_graphs"])
        v_max = int(gbatch["v_max"])
        g_idx = gbatch["graph_idx"]
        l_idx = gbatch["local_idx"]
        edge_src = gbatch["edge_src"]
        edge_dst = gbatch["edge_dst"]
        edge_feat = gbatch["edge_feat"]

        if self.training and edge_drop > 0.0 and edge_src.numel() > 0:
            keep = torch.rand(edge_src.shape[0], device=edge_src.device) > edge_drop
            edge_src = edge_src[keep]
            edge_dst = edge_dst[keep]
            edge_feat = edge_feat[keep]

        rb = af[:, 5]
        ring_f = torch.stack(
            [
                ((rb & 1) != 0).float(),
                ((rb & 2) != 0).float(),
                ((rb & 4) != 0).float(),
                ((rb & 8) != 0).float(),
                ((rb & 16) != 0).float(),
                ((rb & 32) != 0).float(),
            ],
            dim=-1,
        )
        x = torch.cat(
            [
                self.emb_elem(af[:, 0].long()),
                self.emb_deg(af[:, 1].long()),
                self.emb_chg(af[:, 2].long()),
                self.emb_hyb(af[:, 3].long()),
                self.emb_hs(af[:, 4].long()),
                self.emb_val(af[:, 6].long()),
                self.emb_het(af[:, 7].long()),
                ring_f,
            ],
            dim=-1,
        )
        h = self.atom_in(x)
        e_emb = self.edge_emb(edge_feat)

        deg = torch.ones(v_tot, device=h.device, dtype=torch.float32)
        if edge_dst.numel() > 0:
            deg.index_add_(0, edge_dst, torch.ones(edge_dst.shape[0], device=h.device, dtype=torch.float32))
        deg_inv_sqrt = deg.rsqrt().to(h.dtype)

        for layer in self.layers:
            h = layer(h, e_emb, edge_src, edge_dst, deg_inv_sqrt)
        h = self.out_norm(h)

        # Scatter flat atoms -> dense [n_g, v_max, D] for fast attention readout + MaxSim
        h_pad = h.new_zeros((n_g, v_max, h.shape[-1]))
        h_pad[g_idx, l_idx] = h
        a_mask = torch.zeros((n_g, v_max), dtype=torch.bool, device=h.device)
        a_mask[g_idx, l_idx] = True

        # Multi-head attention pooling + mean + max
        attn_logits = self.readout_gate(h_pad).float().masked_fill(~a_mask.unsqueeze(-1), -1e4)
        attn_w = torch.softmax(attn_logits, dim=1)  # [n_g, v_max, 4]
        pooled_heads = torch.einsum("bvk,bvd->bkd", attn_w.to(h_pad.dtype), h_pad).reshape(n_g, -1)

        denom = a_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h_pad.dtype)
        h_mean = (h_pad * a_mask.unsqueeze(-1).to(h_pad.dtype)).sum(dim=1) / denom
        h_max = h_pad.float().masked_fill(~a_mask.unsqueeze(-1), -1e4).max(dim=1).values.to(h_pad.dtype)

        g_mol = F.normalize(self.global_head(torch.cat([pooled_heads, h_mean, h_max], dim=-1)).float(), dim=-1)

        # Per-atom normalized tokens + learned atom importance weights for bidirectional MaxSim
        h_tok = F.normalize(self.atom_tok_proj(h_pad).float(), dim=-1)  # [n_g, v_max, token_dim]
        aw_logits = self.atom_weight_head(h_pad).squeeze(-1).float().masked_fill(~a_mask, -1e4)
        a_weights = torch.softmax(aw_logits, dim=1)  # [n_g, v_max]
        return g_mol, h_tok, a_weights, a_mask


class Spec2GraphV1(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        w = int(cfg["width"])
        emb_dim = int(cfg["embedding"])
        tok_dim = int(cfg["token_dim"])
        n_freq = int(cfg.get("n_freq", 12))
        drop = float(cfg.get("dropout", 0.15))

        # Spectrum Transformer (exact Fourier m/z + prec-loss + 24-adduct input matching v2kit.build_peak_tensor/meta)
        self.register_buffer("freq", (2.0 ** torch.arange(-1, n_freq - 1, dtype=torch.float32)))
        self.adduct_emb = nn.Embedding(int(cfg["n_adducts"]), w)
        self.meta_proj = nn.Sequential(nn.Linear(6, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, w))
        peak_in = 6 + 4 * n_freq
        self.peak_proj = nn.Sequential(nn.Linear(peak_in, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, w))
        self.cls = nn.Parameter(torch.randn(1, 1, w) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=w,
            nhead=int(cfg["heads"]),
            dim_feedforward=w * 4,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spec_encoder = nn.TransformerEncoder(enc_layer, num_layers=int(cfg["layers"]), enable_nested_tensor=False)
        self.spec_norm = nn.LayerNorm(w)
        self.attn_pool = nn.Linear(w, 1)
        self.pool_merge = nn.Sequential(nn.Linear(w * 2, w), nn.LayerNorm(w), nn.GELU())
        self.spec_global_head = nn.Linear(w, emb_dim)
        self.peak_tok_proj = nn.Linear(w, tok_dim)
        self.peak_weight_head = nn.Linear(w, 1)

        # Optional auxiliary FP prediction head (used during training for dense supervision!)
        fp_bits = int(cfg.get("aux_fp_bits", 0))
        self.fp_head = nn.Linear(w, fp_bits) if fp_bits > 0 else None

        # 2D Bond-Aware Molecular Graph Encoder
        self.graph_encoder = MolGraphEncoder(
            g_dim=int(cfg["g_dim"]),
            g_layers=int(cfg["g_layers"]),
            emb_dim=emb_dim,
            token_dim=tok_dim,
            dropout=float(cfg.get("g_dropout", 0.10)),
        )

        # Learnable positive weights for bidirectional Peak<->Atom MaxSim
        self.log_beta_p2a = nn.Parameter(torch.tensor(math.log(4.0)))
        self.log_beta_a2p = nn.Parameter(torch.tensor(math.log(2.0)))

    def encode_spectra(self, peaks: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        b, n, _ = peaks.shape
        a = peaks[:, :, [0, 3]].unsqueeze(-1) * self.freq * math.pi  # [B, P, 2, n_freq]
        feat = torch.cat([peaks, a.sin().flatten(2), a.cos().flatten(2)], dim=-1)
        tokens = self.peak_proj(feat)
        cond = self.adduct_emb(adduct) + self.meta_proj(meta)
        cls = self.cls.expand(b, -1, -1) + cond.unsqueeze(1)
        x = torch.cat([cls, tokens + cond.unsqueeze(1) * 0.2], dim=1)
        pos = torch.arange(n, device=peaks.device).unsqueeze(0)
        p_valid = pos < lengths.unsqueeze(1)  # [B, n] True for real peaks
        key_pad = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=peaks.device), ~p_valid], dim=1)
        h = self.spec_norm(self.spec_encoder(x, src_key_padding_mask=key_pad))
        cls_h = h[:, 0]
        pk_h = h[:, 1:]  # [B, n, w]
        pool_logits = self.attn_pool(pk_h).squeeze(-1).float().masked_fill(~p_valid, -1e4)
        pool_w = torch.softmax(pool_logits, dim=-1).to(pk_h.dtype)
        has_peaks = (lengths > 0).to(pk_h.dtype).unsqueeze(-1)
        mean_h = torch.bmm(pool_w.unsqueeze(1), pk_h).squeeze(1) * has_peaks
        merged = self.pool_merge(torch.cat([cls_h, mean_h], dim=-1))
        z_spec = F.normalize(self.spec_global_head(merged).float(), dim=-1)
        p_tok = F.normalize(self.peak_tok_proj(pk_h).float(), dim=-1)  # [B, n, tok_dim]
        pw_logits = self.peak_weight_head(pk_h).squeeze(-1).float().masked_fill(~p_valid, -1e4)
        p_weights = torch.softmax(pw_logits, dim=1)  # [B, n]
        aux_fp = self.fp_head(merged) if self.fp_head is not None else None
        return z_spec, p_tok, p_weights, p_valid, aux_fp

    def encode_graphs(self, gbatch: dict, edge_drop: float = 0.0):
        return self.graph_encoder(gbatch, edge_drop=edge_drop)

    def maxsim_pair_scores(
        self,
        p_tok: torch.Tensor,      # [B, P, D]
        p_weights: torch.Tensor,  # [B, P]
        p_valid: torch.Tensor,    # [B, P]
        h_tok: torch.Tensor,      # [B, C, V, D]
        a_weights: torch.Tensor,  # [B, C, V]
        a_mask: torch.Tensor,     # [B, C, V]
    ) -> torch.Tensor:
        """Compute bidirectional Peak<->Atom MaxSim for B queries x C candidate graphs."""
        # S: [B, C, P, V]
        S = torch.einsum("bpd,bcvd->bcpv", p_tok, h_tok)
        # Mask invalid atoms for Peak->Atom max
        S_p2a = S.masked_fill(~a_mask.unsqueeze(2), -1e4)
        max_p2a = S_p2a.max(dim=-1).values  # [B, C, P]
        sim_p2a = (max_p2a * p_weights.unsqueeze(1)).sum(dim=-1)  # [B, C]

        # Mask invalid peaks for Atom->Peak max
        S_a2p = S.masked_fill(~p_valid[:, None, :, None], -1e4)
        max_a2p = S_a2p.max(dim=-2).values  # [B, C, V]
        sim_a2p = (max_a2p * a_weights).sum(dim=-1)  # [B, C]

        beta_p2a = self.log_beta_p2a.exp().clamp(0.1, 20.0)
        beta_a2p = self.log_beta_a2p.exp().clamp(0.1, 20.0)
        return beta_p2a * sim_p2a + beta_a2p * sim_a2p
