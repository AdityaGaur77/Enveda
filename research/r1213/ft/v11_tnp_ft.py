"""V11-TNP: fine-tune a published V11 IsomerCross checkpoint toward the hidden domain (timsTOF natural products).

What changes vs jnliang's own V11 training (train_v11_isomer_crossphys.py, reused for data, sampler, loss):
  * starts from a published checkpoint (no from-scratch training), low LR, short cosine schedule
  * anchor weights: timsTOF x4 (as before) but NP by clean library membership (NP_LIBS) x4 instead of the noisy
    pool-source is_np x2, enveda-np-examples another x4 (full arm only; the cv arm never sees them)
  * the model's is_tims flag is never dropped for timsTOF spectra (hidden spectra are all timsTOF)
  * recipe B only: NP-library anchors without timsTOF spectra are shown with is_tims=1 half of the time, so the
    flag=1 pathway (today trained almost only on drug-like enveda-180) also learns NP fragmentation
Arms: cv  = init best_validation_v11, train mids = cv_train_mids minus enveda-np-examples minus r5/r8 keys,
            eval every epoch on TimNP-CV val slates (select half / report half), saves ep{N}.pt
      full = init final_v11, all train mids, no eval, saves ep{N}.pt (the epoch is picked from the cv arm)
"""
import argparse, json, math, os, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--prep", type=Path, required=True, help="ft_prep.py --out dir")
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--arm", choices=["cv", "full"], required=True)
    ap.add_argument("--recipe", choices=["A", "B"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--anchors", type=int, default=36000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time; no new epoch if it would end past this")
    ap.add_argument("--eval_max", type=int, default=0, help="smoke: eval only the first N slates")
    ap.add_argument("--stop_after", type=int, default=0, help="full arm: stop after this epoch (same LR schedule as --epochs)")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke: steps per epoch cap")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.code))
    import train_v11_isomer_crossphys as T
    kit11 = T.kit11

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # T4 (sm75) has no native bf16: is_bf16_supported() may say True via emulation, which is slow -> fp16 + scaler
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    log(f"[tnp {a.arm}{a.recipe}] device={dev} amp={'bf16' if use_bf16 else 'fp16'} args={vars(a)}")

    data = T.LightV11Data(a.data)
    gstore = T.v4t.GraphInRamStore(a.data / "mol_graphs_715k.npz")
    fl = np.load(a.prep / "flags.npz")
    is_enp, is_nplib, hold = fl["is_enp"].astype(bool), fl["is_nplib"].astype(bool), fl["hold"].astype(bool)
    sl = np.load(a.prep / "slates.npz")
    with open(a.prep / "enum.pkl", "rb") as f:
        frag_map, fp_map = pickle.load(f)

    if a.arm == "cv":
        mids = data.cv_train_mids
        mids = mids[~is_enp[mids] & ~hold[mids]]
        leak = np.intersect1d(mids, sl["val_mids"])
        assert len(leak) == 0, f"cv train mids overlap the eval slates: {len(leak)}"
    else:
        mids = data.all_tr_mids
    iso = T.IsomerIndex(data, mids, fp_map)
    m = iso.mids
    w = np.where(data.mol_has_tims[m], 4.0, 1.0) * np.where(is_nplib[m], 4.0, 1.0) * np.where(is_enp[m], 4.0, 1.0)
    f_sz = np.array([len(iso.by_formula[data.formula[x]]) for x in m])
    w *= np.where(f_sz >= 3, 1.5, 1.0)
    iso.sample_probs = w / w.sum()
    log(f"[tnp] train mids {len(m):,}: tims {data.mol_has_tims[m].sum():,} nplib {is_nplib[m].sum():,} enp {is_enp[m].sum():,} "
        f"| anchor share tims {iso.sample_probs[data.mol_has_tims[m]].sum():.2f} nplib {iso.sample_probs[is_nplib[m]].sum():.2f} "
        f"tims&nplib {iso.sample_probs[data.mol_has_tims[m] & is_nplib[m]].sum():.2f}")

    flagup = (a.recipe == "B")

    class DS(T.V11IsomerSlateDataset):
        def __getitem__(self, idx):
            rng = np.random.default_rng(self.seed + idx * 1000003)
            anchor = int(self.anchors[idx])
            negs = self.iso_idx.sample_negatives(anchor, self.K - 1, rng)
            cids = [anchor] + negs
            cvalid = [True] * len(cids)
            while len(cids) < self.K:
                cids.append(anchor); cvalid.append(False)
            a_lo, a_hi = int(self.data.mol_sp_ptr[anchor]), int(self.data.mol_sp_ptr[anchor + 1])
            all_sids = self.data.mol_sp_sids[a_lo:a_hi]
            m_draw = int(rng.choice([1, 2, 3, 4], p=[0.20, 0.25, 0.25, 0.30]))
            m_draw = min(m_draw, self.max_specs, len(all_sids))
            t_flags = self.data.spec_is_tims[all_sids]
            pool_sids = all_sids[t_flags == 1] if (t_flags.any() and rng.random() < 0.85) else all_sids
            if len(pool_sids) > 24:
                pool_sids = rng.choice(pool_sids, size=24, replace=False)
            up = flagup and (not t_flags.any()) and bool(is_nplib[anchor]) and rng.random() < 0.5
            sel = kit11.select_diverse_spectra_indices(
                self.data.adduct_id[pool_sids], self.data.pol[pool_sids], self.data.ce_ev[pool_sids],
                self.data.spec_is_tims[pool_sids], max_specs=m_draw, rng=rng)
            spec_tuples = []
            do_aug = rng.random() < 0.35
            for sid in [int(pool_sids[i]) for i in sel]:
                sa, sb = int(self.data.spec_ptr[sid]), int(self.data.spec_ptr[sid + 1])
                mz = np.array(self.data.peak_mz[sa:sb], dtype=np.float64, copy=True)
                it = np.array(self.data.peak_int[sa:sb], dtype=np.float64, copy=True)
                if do_aug and len(mz) >= 5:
                    mz *= (1.0 + rng.normal(0.0, 2.5e-6, size=len(mz)))
                    it *= np.clip(1.0 + rng.normal(0.0, 0.10, size=len(it)), 0.5, 1.5)
                    mx = float(it.max()) if len(it) else 1.0
                    if mx > 0:
                        keep = (it / mx >= 0.15) | (rng.random(len(it)) > 0.08)
                        if keep.sum() >= 3:
                            mz, it = mz[keep], it[keep]
                st = int(self.data.spec_is_tims[sid])
                # timsTOF flag kept (no dropout); non-tims keep the original 10% path to 0 = they are 0 anyway
                itims = 1.0 if (st == 1 or up) else 0.0
                spec_tuples.append((mz, it, float(self.data.prec_mz[sid]), int(self.data.adduct_id[sid]),
                                    int(self.data.pol[sid]), float(self.data.ce_ev[sid]), float(self.data.ce_known[sid]), itims))
            packed = kit11.pack_multi_spectra_peaks(spec_tuples, max_specs=self.max_specs, peaks_per_spec=self.peaks_per_spec,
                                                     obs_min_rel=0.002)
            frags = [T.unpack_compact_finfo_v11(self.frag_map.get(c), max_atoms=96, max_frags=self.max_frags) for c in cids]
            return {"cids": np.array(cids, dtype=np.int64), "cvalid": np.array(cvalid, dtype=bool), "packed": packed, "frags": frags}

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    model = kit11.V11MultiSpecIsomerCrossPhys(ck["cfg"]).to(dev)
    model.load_state_dict(ck["state_dict"], strict=True)
    cfg = ck["cfg"]
    del ck

    @torch.inference_mode()
    def evaluate(tag):
        model.eval()
        S, val, half, enp = sl["cids"], sl["val_mids"], sl["half"], sl["is_enp"].astype(bool)
        n = len(val) if not a.eval_max else min(a.eval_max, len(val))
        rr = np.zeros(n); sc_all = np.full(S[:n].shape, np.nan, np.float32)
        for i in range(n):
            im = int(val[i]); cids = S[i][S[i] >= 0]; K = len(cids)
            sids = data.by_mol_tims[im]
            sel = kit11.select_diverse_spectra_indices([int(data.adduct_id[s]) for s in sids], [int(data.pol[s]) for s in sids],
                                                       [float(data.ce_ev[s]) for s in sids], [1] * len(sids),
                                                       max_specs=int(cfg["max_specs"]), rng=None)
            sp = [(data.peak_mz[int(data.spec_ptr[sids[r]]):int(data.spec_ptr[sids[r] + 1])].astype(np.float64),
                   data.peak_int[int(data.spec_ptr[sids[r]]):int(data.spec_ptr[sids[r] + 1])].astype(np.float64),
                   float(data.prec_mz[sids[r]]), int(data.adduct_id[sids[r]]), int(data.pol[sids[r]]),
                   float(data.ce_ev[sids[r]]), float(data.ce_known[sids[r]]), 1.0) for r in sel]
            pk = kit11.pack_multi_spectra_peaks(sp, max_specs=int(cfg["max_specs"]), peaks_per_spec=int(cfg["peaks_per_spec"]), obs_min_rel=0.002)
            mp_ = max(int(pk["pk_valid"].sum()), 1)
            sb = {k: torch.from_numpy(v[:mp_]).unsqueeze(0).to(dev) for k, v in pk.items()}
            gb = gstore.collate_ids(cids, dev)
            fr = [T.unpack_compact_finfo_v11(frag_map.get(int(c)), max_atoms=96, max_frags=192) for c in cids]
            mf = max(max(f[4] for f in fr), 1)
            mr = torch.zeros((K, mf, 96), device=dev); fm = torch.zeros((K, mf), device=dev); fc = torch.zeros((K, mf), device=dev)
            fd = torch.zeros((K, mf), dtype=torch.uint8, device=dev); fv = torch.zeros((K, mf), dtype=torch.bool, device=dev)
            for ci, (A, B, C, D, fn) in enumerate(fr):
                if fn > 0:
                    mr[ci, :fn] = torch.from_numpy(A).to(dev); fm[ci, :fn] = torch.from_numpy(B).to(dev)
                    fc[ci, :fn] = torch.from_numpy(C).to(dev); fd[ci, :fn] = torch.from_numpy(D).to(dev); fv[ci, :fn] = True
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                lg, _, _ = model.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            s = lg[0].float().cpu().numpy()
            sc_all[i, :K] = s
            rr[i] = 1.0 / (1.0 + float((s[1:] > s[0]).sum()) + 0.5 * float((s[1:] == s[0]).sum()))
        h, e = half[:n], enp[:n]
        res = dict(tag=tag, n=n, mrr=rr.mean(), mrr_sel=rr[h == 0].mean(), mrr_rep=rr[h == 1].mean(),
                   top1=float((rr == 1).mean()), top1_sel=float((rr[h == 0] == 1).mean()), top1_rep=float((rr[h == 1] == 1).mean()),
                   mrr_enp=rr[e].mean() if e.any() else float("nan"), mrr_noenp=rr[~e].mean())
        np.savez_compressed(a.out / f"eval_{tag}.npz", rr=rr, scores=sc_all)
        model.train()
        return {k: (round(float(v), 5) if not isinstance(v, str) else v) for k, v in res.items()}

    if a.arm == "cv":
        log("[tnp-eval] " + json.dumps(evaluate("ep0")))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and not use_bf16))
    steps_ep = a.anchors // a.bs if not a.max_steps else min(a.max_steps, a.anchors // a.bs)
    total = steps_ep * a.epochs; warm = min(300, max(1, total // 10)); step = 0
    rng = np.random.default_rng(20261213 + (0 if a.arm == "cv" else 1) + (0 if a.recipe == "A" else 2))
    ep_secs = []
    for ep in range(1, (a.stop_after or a.epochs) + 1):
        if a.deadline and ep_secs and time.time() + 1.15 * max(ep_secs) > a.deadline:
            log(f"[tnp] deadline: stop before epoch {ep}")
            break
        t0 = time.time(); model.train()
        ds = DS(iso.sample_epoch_anchors(steps_ep * a.bs, rng), data, iso, frag_map, K=a.k, max_specs=4, peaks_per_spec=32,
                max_frags=192, seed=int(rng.integers(0, 1_000_000_000)))
        dl = DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers, collate_fn=T.collate_v11_batch,
                        pin_memory=(dev.type == "cuda"), drop_last=True,
                        multiprocessing_context=("fork" if (a.workers and os.name != "nt") else None))  # DS is a closure: needs fork
        tl = tacc = 0.0; nb = 0
        for b in dl:
            lr = a.lr * (step + 1) / warm if step < warm else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g in opt.param_groups:
                g["lr"] = lr
            gb = gstore.collate_ids(b["all_cids"], dev)
            sbatch = {k: v.to(dev, non_blocking=True) for k, v in b["sbatch"].items()}
            cvalid = b["cvalid"].to(dev)
            args5 = [b[k].to(dev, non_blocking=True) for k in ("m_ret", "f_mass", "f_cost", "f_depth", "f_valid")]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                logits, zs, zm = model.forward_slates(sbatch, gb, *args5, K=b["K"], edge_drop=0.05)
            loss, _, _ = kit11.v11_isomer_loss(logits, cvalid, zs, zm, model.log_tau_iso, model.log_tau_glob, w_glob=0.15, label_smoothing=0.03)
            if not torch.isfinite(loss):
                log(f"[tnp] non-finite loss at step {step}, skipped"); step += 1; continue
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            with torch.no_grad():
                tacc += float((logits.masked_fill(~cvalid, -1e4).argmax(1) == 0).float().mean())
            tl += loss.item(); nb += 1; step += 1
            if nb % 250 == 0:
                log(f"  [tnp {a.arm}{a.recipe}] ep{ep} step {nb}/{steps_ep} loss {tl/nb:.4f} acc {tacc/nb:.3f} lr {lr:.2e} {time.time()-t0:.0f}s")
            if nb >= steps_ep:
                break
        sd = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
        rec = dict(epoch=ep, loss=round(tl / max(nb, 1), 4), tr_acc=round(tacc / max(nb, 1), 4), steps=nb, secs=round(time.time() - t0, 1))
        if a.arm == "cv":
            rec.update(evaluate(f"ep{ep}"))
        torch.save({"cfg": cfg, "state_dict": sd, "epoch": ep, "val": rec, "ft": dict(arm=a.arm, recipe=a.recipe, lr=a.lr, init=str(a.init))},
                   a.out / f"ep{ep}.pt")
        ep_secs.append(time.time() - t0)
        log("[tnp-ep] " + json.dumps(rec))
    log("[tnp] done")


if __name__ == "__main__":
    main()
