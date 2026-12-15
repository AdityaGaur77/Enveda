# Append LAST to casmi26-a511-nist.ipynb.
# Test-time adaptation of the popwenman v80 Sanpier-architecture spectrum->candidate scorer.
# The scoring rerun is fail-closed; every commit run is a dry run.
import os
import sys
import json
import time
import math
import random
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_TTA_LIBRARY_TAU = 0.90
_TTA_EPOCHS = 3
_TTA_MAX_PSEUDO = 100
_TTA_MIN_PSEUDO = 8
_TTA_LR = 1.0e-5
_TTA_ALPHA = 0.35
_TTA_HEAD = 5
_TTA_MAX_SECONDS = 900.0
_TTA_SESSION_HOURS = 8.85
_TTA_SEED = 20261129


def _tta_sha(data):
    return hashlib.sha256(data).hexdigest()


def _tta_atomic_write(path, data):
    path = Path(path)
    temp = path.with_name(path.name + '.tta_tmp')
    with open(temp, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _tta_audit_write(root, audit):
    try:
        payload = (json.dumps(audit, indent=2, allow_nan=False) + '\n').encode('utf-8')
        _tta_atomic_write(Path(root) / 'tta_audit.json', payload)
    except Exception as exc:
        print(f'[tta] audit write failed: {type(exc).__name__}: {exc}', flush=True)
    print('[tta] ' + json.dumps(audit, sort_keys=True, default=str), flush=True)


def _tta_load_model(bundle, device, checkpoint='final_model.pt'):
    """Load the pinned kit in a private namespace; return model, features, config."""
    bundle = Path(bundle)
    config_name = 'config_used.json' if (bundle / 'config_used.json').is_file() else 'config.json'
    required = ['model.py', 'features.py', config_name, checkpoint]
    missing = [name for name in required if not (bundle / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{bundle}: missing {missing}')
    tag = '_tta_kit_' + hashlib.sha1(str(bundle).encode('utf-8')).hexdigest()[:10]
    modules = {}
    for name in ('features', 'model'):
        module_name = tag + '_' + name
        spec = importlib.util.spec_from_file_location(module_name, bundle / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    import torch
    cfg = json.loads((bundle / config_name).read_text(encoding='utf-8'))
    model = modules['model'].SpectrumCandidateModel(cfg)
    state = torch.load(bundle / checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state['state_dict'])
    model.to(device).eval()
    return model, modules['features'], cfg


def _tta_spectra(frame, features, cfg):
    """Build exactly the kit's 96x4 peak tokens and metadata for one molecule."""
    records = []
    for row in frame.itertuples(index=False):
        try:
            peaks, count = features.peaks(row.ms2_mzs, row.ms2_normalized_intensities,
                                          row.precursor_mz, cfg['max_peaks'])
            if count < cfg['min_peaks']:
                continue
            meta, adduct = features.metadata(row.precursor_mz, row.adduct,
                                             row.ionization_mode, row.collision_energy_ev)
            records.append((peaks, count, meta, adduct))
        except (ValueError, TypeError):
            continue
    if not records:
        raise ValueError('no usable spectra')
    # Bound pathological inputs; the ordinary hidden molecules have only a few rows.
    records = records[:64]
    return {
        'x': np.stack([r[0] for r in records]).astype(np.float32),
        'lengths': np.asarray([r[1] for r in records], dtype=np.int64),
        'meta': np.stack([r[2] for r in records]).astype(np.float32),
        'adduct': np.asarray([r[3] for r in records], dtype=np.int64),
    }


def _tta_batch(item, device):
    import torch
    return (torch.as_tensor(item['x'], device=device),
            torch.as_tensor(item['lengths'], dtype=torch.long, device=device),
            torch.as_tensor(item['meta'], device=device),
            torch.as_tensor(item['adduct'], dtype=torch.long, device=device))


def _tta_prepare(mid, smiles, query, features, cfg, fp_cache):
    if mid not in query or not 2 <= len(smiles) <= 25 or len(set(smiles)) != len(smiles):
        raise ValueError(f'{mid}: invalid candidate list or missing spectra')
    fps = []
    for text in smiles:
        if text not in fp_cache:
            fp_cache[text] = features.structure(text, cfg['fp_bits'])[-1].astype(np.float32)
        fps.append(fp_cache[text])
    item = _tta_spectra(query[mid], features, cfg)
    item.update(molecule_id=mid, smiles=list(smiles), fp=np.stack(fps).astype(np.float32), positive=0)
    return item


def _tta_adapt(model, cfg, items, device, epochs, lr, deadline, seed=_TTA_SEED):
    """Listwise positive-vs-other-candidates CE plus a weak fingerprint auxiliary loss."""
    import torch
    from torch.nn import functional as F
    if not items:
        raise ValueError('no pseudo-labelled training items')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    # Adapt only the last spectrum block and output heads; the molecule tower stays fixed.
    for module in (model.transformer.layers[-1], model.norm, model.spec_projection, model.fp_head):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
            trainable.append(parameter)
    n_trainable = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1.0e-4)
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, int(epochs) + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError('TTA deadline before epoch ' + str(epoch))
        model.train()
        model.molecule.eval()  # no candidate-embedding dropout and no candidate gradient
        losses = []
        for index in rng.permutation(len(items)):
            if time.monotonic() >= deadline:
                raise TimeoutError(f'TTA deadline in epoch {epoch}')
            item = items[int(index)]
            fp = torch.as_tensor(item['fp'], device=device)
            with torch.no_grad():
                molecule = model.encode_molecules(fp)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                z, pred = model.encode_spectra(*_tta_batch(item, device))
                z, pred = z.mean(0), pred.mean(0)
                scores = ((molecule @ z) / cfg['temperature'] +
                          cfg['fp_score_weight'] * (fp @ pred) / cfg['fp_bits'])
                target = torch.tensor([int(item.get('positive', 0))], device=device)
                retrieval = F.cross_entropy(scores.unsqueeze(0), target)
                auxiliary = F.binary_cross_entropy_with_logits(
                    pred, fp[int(item.get('positive', 0))], pos_weight=torch.tensor(3.0, device=device))
                loss = retrieval + 0.10 * auxiliary
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite TTA loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), 'steps': len(losses)})
        print(f'[tta] epoch {epoch}/{epochs} loss {history[-1]["loss"]:.5f} steps {len(losses)}', flush=True)
    model.eval()
    return history, n_trainable


def _tta_score(model, cfg, item, device):
    import torch
    with torch.inference_mode():
        fp = torch.as_tensor(item['fp'], device=device)
        molecule = model.encode_molecules(fp)
        z, pred = model.encode_spectra(*_tta_batch(item, device))
        z, pred = z.mean(0), pred.mean(0)
        scores = ((molecule @ z) / cfg['temperature'] +
                  cfg['fp_score_weight'] * (fp @ pred) / cfg['fp_bits'])
    result = scores.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError('nonfinite adapted score')
    return result


def _tta_fused_order(scores, alpha=_TTA_ALPHA, head=_TTA_HEAD):
    """Conservative residual rerank of the first five; candidate set and tail are fixed."""
    scores = np.asarray(scores, dtype=np.float64)
    n = min(int(head), len(scores))
    if n < 2:
        return np.arange(len(scores), dtype=int)
    local = scores[:n]
    scale = float(local.std())
    if scale < 1.0e-8:
        return np.arange(len(scores), dtype=int)
    z = (local - local.mean()) / max(scale, 1.0e-6)
    fused = -np.log(np.arange(1, n + 1, dtype=np.float64)) + float(alpha) * z
    order = np.argsort(-fused, kind='stable')
    return np.r_[order, np.arange(n, len(scores), dtype=int)]


def _tta_main():
    started = time.monotonic()
    root = Path(globals().get('ROOT', Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()))
    submission = root / 'submission.csv'
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    original = submission.read_bytes() if submission.is_file() else None
    audit = {
        'status': 'pending', 'is_rerun': is_rerun, 'library_tau': _TTA_LIBRARY_TAU,
        'epochs_requested': _TTA_EPOCHS, 'lr': _TTA_LR, 'fusion_alpha': _TTA_ALPHA,
        'fusion_head': _TTA_HEAD, 'original_sha256': _tta_sha(original) if original is not None else None,
    }
    if not is_rerun:
        audit.update(status='commit dry run: submission.csv untouched', changed=0, rank1_changed=0,
                     elapsed_seconds=round(time.monotonic() - started, 3))
        _tta_audit_write(root, audit)
        return
    try:
        if original is None:
            raise FileNotFoundError(submission)
        if not bool(globals().get('PIPELINE_DONE', True)):
            raise RuntimeError('pipeline not done')
        t0 = globals().get('NB_T0')
        session_left = (_TTA_SESSION_HOURS * 3600.0 - (time.time() - float(t0))) if t0 else 3600.0
        budget = min(_TTA_MAX_SECONDS, session_left - 120.0)
        if budget < 300.0:
            raise TimeoutError(f'insufficient session time: {session_left:.0f}s left')
        deadline = started + budget
        audit.update(session_left_seconds=round(session_left, 1), budget_seconds=round(budget, 1))

        import torch
        evidence_path = root / 'frozen_candidate_evidence.parquet'
        query_path = root / 'effective_query_spectra.parquet'
        for path in (evidence_path, query_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        base = pd.read_csv(submission, dtype=str, keep_default_na=False)
        if list(base.columns) != ['molecule_id', 'smiles'] or base.molecule_id.duplicated().any():
            raise ValueError('invalid submission schema')
        base['molecule_id'] = base.molecule_id.astype(str)
        evidence = pd.read_parquet(evidence_path, columns=['molecule_id', 'smiles', 'baseline_rank', 'processed', 'library_max'])
        evidence['molecule_id'] = evidence.molecule_id.astype(str)
        processed = set(evidence.loc[evidence.processed.astype(bool), 'molecule_id'])
        lib = evidence.groupby('molecule_id').library_max.max()
        frozen_leader = evidence[evidence.baseline_rank.eq(1)].drop_duplicates('molecule_id')
        positive = dict(zip(frozen_leader.molecule_id, frozen_leader.smiles.astype(str)))
        query_frame = pd.read_parquet(query_path)
        query_frame['molecule_id'] = query_frame.molecule_id.astype(str)
        query = {mid: frame for mid, frame in query_frame.groupby('molecule_id', sort=False)}
        sure = {mid for mid in base.molecule_id if mid in processed and float(lib.get(mid, 0.0)) >= _TTA_LIBRARY_TAU}
        pseudo_ids = sorted(sure)[:_TTA_MAX_PSEUDO]
        audit.update(molecules=len(base), library_sure=len(sure))

        bundle = globals().get('OURS_BUNDLE', Path('/kaggle/working/ours_bundle'))
        if not Path(bundle).is_dir():
            raise FileNotFoundError('v80 ours_bundle not found: ' + str(bundle))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, features, cfg = _tta_load_model(bundle, device)
        audit.update(device=device.type, model='popwenman/casmi26-scorer-train-v80 final_model.pt',
                     parameters=sum(p.numel() for p in model.parameters()))
        fp_cache = {}
        train_items = []
        for mid in pseudo_ids:
            if time.monotonic() >= deadline:
                raise TimeoutError('TTA deadline while preparing pseudo-labels')
            text = str(base.loc[base.molecule_id.eq(mid), 'smiles'].iloc[0])
            try:
                smiles = text.split(';')
                # library_max certifies the frozen pipeline's leader, not a later VT replacement.
                target = positive[mid]
                if target not in smiles:
                    continue
                item = _tta_prepare(mid, smiles, query, features, cfg, fp_cache)
                item['positive'] = smiles.index(target)
                train_items.append(item)
            except (ValueError, TypeError, KeyError):
                continue
        if len(train_items) < _TTA_MIN_PSEUDO:
            raise ValueError(f'only {len(train_items)} usable pseudo-labels; need {_TTA_MIN_PSEUDO}')
        audit.update(pseudo_labels=len(train_items), pseudo_positive='frozen baseline_rank 1')
        history, n_trainable = _tta_adapt(model, cfg, train_items, device, _TTA_EPOCHS,
                                          _TTA_LR, deadline)
        audit.update(epochs_completed=len(history), trainable_parameters=n_trainable,
                     initial_loss=history[0]['loss'], final_loss=history[-1]['loss'], loss_history=history)

        rows = []
        changed = rank1_changed = rescored = 0
        for row in base.itertuples(index=False):
            if time.monotonic() >= deadline:
                raise TimeoutError('TTA deadline while rescoring')
            mid = str(row.molecule_id)
            smiles = str(row.smiles).split(';')
            new = list(smiles)
            if mid not in sure:
                item = _tta_prepare(mid, smiles, query, features, cfg, fp_cache)
                scores = _tta_score(model, cfg, item, device)
                order = _tta_fused_order(scores)
                new = [smiles[int(i)] for i in order]
                rescored += 1
            if len(new) != len(smiles) or set(new) != set(smiles) or len(set(new)) != len(new):
                raise AssertionError(f'{mid}: candidate set changed')
            changed += new != smiles
            rank1_changed += new[0] != smiles[0]
            rows.append((mid, ';'.join(new)))
        result = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
        if not result.molecule_id.tolist() == base.molecule_id.tolist():
            raise AssertionError('molecule order changed')
        lists = result.smiles.str.split(';')
        if not lists.map(len).between(1, 25).all() or not lists.map(lambda x: all(x) and len(set(x)) == len(x)).all():
            raise AssertionError('invalid adapted submission')
        _tta_atomic_write(root / 'submission_pre_tta.csv', original)
        output = result.to_csv(index=False).encode('utf-8')
        _tta_atomic_write(submission, output)
        audit.update(status='applied', changed=changed, rank1_changed=rank1_changed,
                     rescored=rescored, protected=len(base) - rescored,
                     output_sha256=_tta_sha(submission.read_bytes()))
    except Exception as exc:
        # No write is attempted before every computation and validation succeeds.
        # If a future edit moves a write earlier, restore the exact original bytes here.
        if original is not None and (not submission.is_file() or submission.read_bytes() != original):
            _tta_atomic_write(submission, original)
        audit.update(status=f'fail-closed: {type(exc).__name__}: {str(exc)[:300]}',
                     error=f'{type(exc).__name__}: {str(exc)[:500]}', changed=0, rank1_changed=0,
                     output_sha256=_tta_sha(submission.read_bytes()) if submission.is_file() else None)
    audit['elapsed_seconds'] = round(time.monotonic() - started, 3)
    _tta_audit_write(root, audit)


_tta_main()
