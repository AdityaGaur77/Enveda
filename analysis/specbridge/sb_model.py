"""Standalone SpecBridge inference (2026-11-08), written from the read-through of the SpecBridge code
(github.com/pietroluigiwilli/SpecBridge_fork = mirror of HassounLab/SpecBridge, MIT; weights Zenodo 18357418, MIT).
Imports NO downloaded code. Weights load with torch.load(weights_only=True) or safetensors only.

Inference path (specbridge/eval/predict_smiles.py + notebook.py):
  peaks [B,N,2] = (m/z, intensity / max), all peaks, zero padded, NO precursor token
  -> DreaMS backbone (SSL architecture: 7 layers, d_model 1024, graphormer m/z diffs) -> mean pool over real peaks
  -> spec.proj: Linear(1024,2048) GELU Linear(2048,2048) LayerNorm -> unit norm  (z_s)
  -> mapB: ProcrustesResidualMapper  W(2048->768) + 8 residual blocks  -> mu  (query, ChemBERTa space)
  candidates: ChemBERTa (Derify/ChemBERTa_augmented_pubchem_13m) CLS of last_hidden_state, RDKit canonical SMILES
  score = cos(mu, cls)
The DreaMS backbone layers below follow work/dreams/dl/dreams_minimal_model.py (hengck23 port, checked against
DreaMS/dreams/models/dreams/{dreams,layers}.py and models/layers/feed_forward.py of the fork).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

D_PEAK, D_FOURIER, D_MODEL, N_LAYERS, N_HEADS = 44, 980, 1024, 7, 8
MAX_MZ = 1000.0


class FF(nn.Module):           # dreams FeedForward(act_last=True, ReLU); key layout ff.<i>
    def __init__(self, i, o, h, depth):
        super().__init__()
        L = []
        for l in range(depth):
            L.append(nn.Linear(i if l == 0 else h, o if l == depth - 1 else h))
            if l != depth - 1:
                L.append(nn.Dropout(0.0))
            L.append(nn.ReLU())
        self.ff = nn.Sequential(*L)

    def forward(self, x):
        return self.ff(x)


class Fourier(nn.Module):      # strategy lin_float_int, x_min 1e-4, x_max 1000
    def __init__(self):
        super().__init__()
        b = [1.0 / (1e-4 * i) for i in range(2, math.ceil(1 / 1e-4), 2)] + [1.0 / i for i in range(2, math.ceil(MAX_MZ))]
        self.b = nn.Parameter(torch.tensor(b, dtype=torch.float32).unsqueeze(0), requires_grad=False)

    def forward(self, x):
        x = 2 * torch.pi * (x @ self.b)
        return torch.cat((torch.cos(x), torch.sin(x)), -1)


class MHA(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(4 * D_MODEL, D_MODEL))
        self.hd = D_MODEL // N_HEADS

    def forward(self, x, mask, gd):
        bs, n, _ = x.shape
        q, k, v = F.linear(x, self.weights[:3 * D_MODEL]).chunk(3, -1)
        q, k, v = (t.reshape(bs, n, N_HEADS, self.hd).transpose(1, 2) for t in (q, k, v))
        a = (q @ k.transpose(-2, -1)) * self.hd ** -0.5 + gd.sum(-1).unsqueeze(1)
        a = a.masked_fill(mask.unsqueeze(1).unsqueeze(-1), -1e9)      # DreaMS mask orientation (query rows)
        o = (torch.softmax(a, -1) @ v).transpose(1, 2).reshape(bs, n, D_MODEL)
        return F.linear(o, self.weights[3 * D_MODEL:])


class TFF(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(D_MODEL, 4 * D_MODEL, bias=False)
        self.out_proj = nn.Linear(4 * D_MODEL, D_MODEL, bias=False)

    def forward(self, x):
        return self.out_proj(F.relu(self.in_proj(x)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.atts = nn.ModuleList([MHA() for _ in range(N_LAYERS)])
        self.ffs = nn.ModuleList([TFF() for _ in range(N_LAYERS)])
        self.scales = nn.ModuleList([nn.LayerNorm(D_MODEL) for _ in range(2 * N_LAYERS + 1)])

    def forward(self, x, mask, gd):
        for i in range(N_LAYERS):
            x = x + self.atts[i](self.scales[2 * i](x), mask, gd)
            x = x + self.ffs[i](self.scales[2 * i + 1](x))
        return self.scales[-1](x)


class DreaMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.ff_peak = FF(2, D_PEAK, D_PEAK, 1)
        self.fourier_enc = Fourier()
        self.ff_fourier = FF(2 * self.fourier_enc.b.shape[1], D_FOURIER, 512, 5)
        self.transformer_encoder = Encoder()

    def forward(self, spec):
        mask = spec[:, :, 0] == 0
        pe = self.ff_peak(spec / spec.new_tensor([MAX_MZ, 1.0]))
        ff = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        return self.transformer_encoder(torch.cat([pe, ff], -1), mask, ff.unsqueeze(2) - ff.unsqueeze(1))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln, self.fc1, self.fc2 = nn.LayerNorm(d), nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class Mapper(nn.Module):
    def __init__(self, d_in, d_out, n_blocks, hidden, gaussian):
        super().__init__()
        self.W = nn.Linear(d_in, d_out)
        self.blocks = nn.ModuleList([Block(d_out, hidden) for _ in range(n_blocks)])
        self.lv = nn.Linear(d_out, d_out) if gaussian else None

    def forward(self, x):
        x = self.W(x)
        for b in self.blocks:
            x = b(x)
        return x


class SpecSide(nn.Module):
    def __init__(self, cond, hidden):
        super().__init__()
        self.dreams = DreaMS()
        self.proj = nn.Sequential(nn.Sequential(nn.Linear(D_MODEL, hidden), nn.GELU(), nn.Linear(hidden, cond)),
                                  nn.LayerNorm(cond))


class SpecBridge(nn.Module):
    """spec + mapB only (ChemBERTa is loaded separately from safetensors)."""

    def __init__(self, sd):
        super().__init__()
        cond, hidden = sd['spec.proj.0.2.weight'].shape[0], sd['spec.proj.0.0.weight'].shape[0]
        d_mol = sd['mapB.W.weight'].shape[0]
        nb = 1 + max(int(k.split('.')[2]) for k in sd if k.startswith('mapB.blocks.'))
        mh = sd['mapB.blocks.0.fc1.weight'].shape[0]
        self.spec = SpecSide(cond, hidden)
        self.mapB = Mapper(cond, d_mol, nb, mh, 'mapB.lv.weight' in sd)
        mine = {k: v for k, v in sd.items() if k.startswith(('spec.', 'mapB.')) and 'Fourier frequencies' not in k}
        missing, unexpected = self.load_state_dict(mine, strict=False)
        missing = [k for k in missing if k != 'spec.dreams.fourier_enc.b']
        if missing or unexpected:
            raise RuntimeError(f'state dict mismatch: missing {missing[:10]} unexpected {unexpected[:10]}')
        self.info = dict(cond=cond, hidden=hidden, d_mol=d_mol, n_blocks=nb, mapper_hidden=mh)

    @torch.inference_mode()
    def query(self, peaks):
        """peaks [B,N,2] (m/z, intensity/max), zero padded -> unit-norm query [B, d_mol]."""
        seq = self.spec.dreams(peaks)
        m = (peaks[..., 0] > 0).float()
        z0 = (seq * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1.0)
        z = self.spec.proj(z0)
        z = z / (z.norm(dim=-1, keepdim=True) + 1e-8)
        return F.normalize(self.mapB(z), dim=-1)


class ChemBERTa:
    def __init__(self, folder, sd=None):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.mdl = AutoModel.from_pretrained(folder, use_safetensors=True).eval()
        if sd is not None:            # the adapter checkpoint may carry its own (frozen) ChemBERTa copy
            cm = {k[len('chem_mdl.'):]: v for k, v in sd.items() if k.startswith('chem_mdl.')}
            if cm:
                own = self.mdl.state_dict()
                diff = max(float((own[k] - v).abs().max()) for k, v in cm.items() if k in own and own[k].shape == v.shape)
                self.ckpt_diff = diff
                self.mdl.load_state_dict(cm, strict=False)

    @torch.inference_mode()
    def embed(self, smiles, bs=256):
        out = []
        for i in range(0, len(smiles), bs):
            t = self.tok(smiles[i:i + bs], padding=True, truncation=True, return_tensors='pt')
            out.append(self.mdl(**t).last_hidden_state[:, 0])
        return F.normalize(torch.cat(out), dim=-1)
