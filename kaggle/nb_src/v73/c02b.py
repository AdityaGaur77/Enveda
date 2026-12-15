# ===== v30 experiment knobs: experiments edit only this dict =====
CFG = dict(
    POOLPOP_MU=0.15,                  # popularity weight in the engine-1 list re-rank (pop units: log1p SID + log1p PMID)
    POP_LAM=0.25, POP_UNION=200,      # PubChem-only channel popularity weight and popularity union depth
    NP_W_LOTUS=0.0, NP_W_NPATLAS=0.0, # extra prior (pop units) for LOTUS / NPAtlas members in the engine-1 re-rank
    TOPN=60, ICE_LAM=1.0, GL_LAM=1.0, ICE_BUDGET=5400, GL_BUDGET=4000,
    ALPHA=0.6, KRR=3.0,               # weighted reciprocal-rank fusion: engine-2 weight and rank offset
    LIB_TAU=0.9, REL_TH=600.0,        # PubChem merge gate
    FINAL_FILTER='none',              # probe: 'none' | 'train' | 'coconut' | 'pubchem' | 'gen'
    POOLCH_BETA=0.0, POOLCH_POP_LAM=0.25,   # v32 clean pool channel: RRF vote weight on the final list, its popularity weight
    FINAL_SOURCE='v29',               # 'v29' or 'poolch' (probe: submit the clean pool channel alone)
    TRAIN_GATE_TAU=0.0,               # v33: train candidates with library max-sim below this move behind the others
    VEND_W_NPSPEC=0.0, VEND_W_BIOACT=0.0, VEND_W_TCM=0.0, VEND_W_LNVEND=0.0,   # v34 vendor bonus (pop units)
    FINAL_POP_LAM=0.0,                # v31: popularity as a third re-scorer of same-formula groups in the final list
    ENG_PAIR_W=0.0,                   # v45: engine-2 pair-LambdaRank tail weight (public v44: 0.15, top-1 kept; 0 = off)
    ICE_MAX_MOLS=0,                   # v45: ICEBERG only for the N molecules with the lowest lib_max (0 = all)
    ICE_GATE_TAU=99.0,                # v45: ICEBERG only for molecules with lib_max below this
    FINAL_CLEAN=0,                    # v45: 1 = drop unparsable SMILES and score-key duplicates from the final lists
    ICE_MH_ONLY=0,                    # v45: 1 = ICEBERG uses [M+H]+ spectra only (GLACIER already does)
    ENG1_BANK='full1',                # v45: engine-1 FPNet bank: 'full1' | 'full1+A' | 'full1+A+B' (logits averaged)
    PC_BANK='AB',                     # v45: PubChem-channel FPNet bank: 'AB' (v3 A+B) | 'AB+full1'
    FUSE_MODE='z',                    # v45: isomer re-scoring: 'z' (public, per-group z) | 'global' (one scale per column)
    GL_BASE=0,                        # v46: 1 = GLACIER also re-scores the engine-1 base lists when ICEBERG has no scores
    PROMO_S_TAU=99.0, PROMO_POP_TAU=5.0,   # v47: top PubChem-only guess -> rank 1 if S > S_TAU and pop >= POP_TAU (public b417: 6, 5)
    PROMO_REL_TAU=1e18,               # v47: ... or if rel (PubChem f.z lead over the best pool f.z) > this (public V18: 250)
    ENG_SEEDS=2, ENG_N_ANALOG=200,    # v48: engine-2 ranker seeds and analog depth (public Apex v180: 4, 250)
    ADDUCT_RECON=0,                   # v48: 1 = snap mislabelled adducts to the molecule's median neutral mass (v180)
    SHIELD_LIB=0, SHIELD_CONS=0,      # v48: keep rank 1 fixed for a library hit (lib_max >= LIB_TAU) / when both engines agree
    ALPHA_LOW=0.0, ALPHA_LOW_TAU=0.70,  # v48: engine-2 RRF weight when lib_max < ALPHA_LOW_TAU (0 = off; v180: 0.70)
    DIVERSIFY=0, BACKFILL=0,          # v48: formula cap in ranks 8-25 / fill lists shorter than 25 from engine 2 (v180)
    PC_JOIN_N=0, PC_JOIN_MAX_LIB=0.7,  # v49: best N PubChem-only proposals enter the v1 engine when library_max < MAX_LIB
    PC_JOIN_ORDER='first',            #   (public huseyinemreaksoy join, LB 0.409 -> 0.420 with N 50, max lib 0.7); 0 = off
    METRIC_FUSE=0,                    # v50: two-engine RRF with one vote per OFFICIAL metric identity per engine, ranks
                                      #   compacted after duplicates (public flexonafft "metric-identity fusion", LB 0.436)
    METRIC_TAIL=0,                    # v50: final pass: drop metric-identity duplicates, fill free slots from the fusion
                                      #   overflow, base tail, engine 2 and PubChem lists; never demotes (public V1.1)
    FUSE_N=40,                        # v51: fused-list depth GLACIER re-orders (public samanyu1808 casmi-v13: 80)
    ICE_NOGL=0,                       # v51: 1 = ICEBERG runs only for molecules without [M+H]+ spectra (GLACIER blind) and
                                      #   re-orders only their final fused list and PubChem list (public casmi-v14, LB 0.438)
    FRAG_GAP_LAM=0.0,                 # v52: MetFrag-lite weight for final lists no simulator covers (public 'gap': 0.5)
    GL_NOMH=0,                        # v52: 1 = GLACIER scores [M+Na]+ spectra of molecules without any [M+H]+ spectrum
    CONS_BACKFILL=0,                  # v53: weak-library molecules (lib_max < LIB_TAU): base-list ranks 26-TOPN that engine 2
                                      #   also lists get their engine-1 vote 1/(KRR + rank) back (public consensus backfill)
    GL_ALLCAND=0,                     # v54: 1 = GLACIER/ICEBERG score every listed candidate, not only same-formula groups
                                      #   of >= 2 inside each source list (singletons stay unscored today)
    GL_XFORM_LAM=0.0,                 # v54: > 0 = after the same-formula re-rank, re-order the whole fused list by
                                      #   z(1/(KRR+rank)) + lam z(GLACIER) across formulas (needs GL_ALLCAND for coverage)
    FRAG_ALL_LAM=0.0,                 # v54: > 0 = MetFrag-lite as a 2nd re-scorer next to GLACIER in every same-formula group
    GL_INSTR='auto',                  # v56: GLACIER instrument token: 'auto' (timsTOF -> QTOF) | 'Orbitrap' | 'QTOF';
                                      #   v57: 'Unknown' = the timsTOF slot of fine-tune v2 (casmi26-glacier-ft2)
    GL_CE_MODE='mean',                # v56: 'mean' (one prediction at the mean CE) | 'each' (merged-CE spectra: one prediction
                                      #   per listed CE, summed like the runner's no-CE path)
    GL_CKPT='',                       # v56: file name of a fine-tuned GLACIER checkpoint under /kaggle/input ('' = MassSpecGym)
    GL_ADDUCTS='mh',                  # v56: spectra GLACIER scores: 'mh' ([M+H]+) | 'nomh' (all 10 adducts for molecules
                                      #   without [M+H]+) | 'all' (all 10 adducts everywhere); 'nomh'/'all' need GL_CKPT
    GL_ENS='',                        # v58: '' | 'raw' | 'z' = average the (fine-tuned) GLACIER scores with a 2nd run of the
    GL_ENS_W=1.0,                     #   stock checkpoint on [M+H]+ (raw similarities or per-molecule z); GL_ENS_W = its weight
    GL_BLIND_CKPT='',                 # v59: fine-tuned GLACIER checkpoint used ONLY for molecules without [M+H]+ spectra
    GL_BLIND_INSTR='Unknown',         #   (stock GLACIER is blind there); all 10 adducts; its instrument slot
    GL_LAM_HI=-1.0, GL_HI_TAU=0.9,    # v63: GLACIER weight in the final list for molecules whose library match is weak
                                      #   (lib_max < GL_HI_TAU); the rest keep GL_LAM. -1 = off (GL_LAM everywhere)
    E2R2=0,                           # v73: 1 = engine-2 top-1 moved to rank 2 unless it leads (public 0.464 v48 overlay)
    ENG2_PLITE=0,                     # v73: 1 = engine 2 + PubChemLite CC0 candidates + sergiomalv ChEBI/LIPID MAPS (0.464)
    ENG2_PV8=0,                       # v73: 1 = engine-2 prvsiyan ranker bag 8 seeds (4) + PYTHONHASHSEED 0 (0.464)
    PC_P464=0,                        # v73: 1 = PubChem channel of the public 0.464 (fold0 FPNet, composite prior, supplements)
    GEN_N_ANALOG=0,                   # v73: engine-1 generator analog parents (0 = engine default 6; Kino Lutor: 20)
    CL1_W=0.0,                        # v72: weight of the CL1 contrastive list as 3rd fused list (0 = off; replaces ENG2B list when > 0)
    CL1_CKPT='cl1_out/best.pt',       # v72: CL1 checkpoint, glob pattern searched under /kaggle/input/**/
    CL1_VOTES_ONLY=1,                 # v72: CL1 list only votes for candidates already in the engine-1/engine-2 lists
    CL1_TOPK=40,                      # v72: CL1 list length per molecule
    ENG2B_VOTES_ONLY=0,               # v71: 1 = the 3rd list only adds votes to candidates already in the engine-1/2 lists
    ENG2B_W=0.0,                      # v70: weight of a 3rd fused list = engine 2 re-run with megayak's FPNets (0 = off)
    MIST_PC_LAM=0.0,                  # v64: MIST weight when re-ordering the PubChem-only list (weak library match)
    MIST_LAM=0.0,                     # v64: weight of the MIST (NPLIB1, MS-GPT release) fingerprint re-scorer in the final
                                      #   list's same-formula groups, next to GLACIER (needs dataset casmi26-mist-nplib1)
    GL_ENS_EXTRA='',                  # v60: more ensemble members, 'ckpt pattern|slot;ckpt pattern|slot' (slot QTOF | Unknown);
                                      #   each scores [M+H]+ and enters the GL_ENS mean with weight 1 (needs GL_ENS)
)
os.environ['CASMI_ENG_PAIR_W'] = str(CFG['ENG_PAIR_W'])
POP_LAM, POP_UNION = CFG['POP_LAM'], CFG['POP_UNION']
os.environ['CASMI_POP_LAM'] = str(POP_LAM); os.environ['CASMI_POP_UNION'] = str(POP_UNION)
LIB_TAU, REL_TH = CFG['LIB_TAU'], CFG['REL_TH']
TOPN, ICE_LAM, ICE_BUDGET = CFG['TOPN'], CFG['ICE_LAM'], CFG['ICE_BUDGET']
VEND_W = [CFG['VEND_W_NPSPEC'], CFG['VEND_W_BIOACT'], CFG['VEND_W_TCM'], CFG['VEND_W_LNVEND']]
VEND_DIR = os.path.dirname(find('pc_vflags.npy')) if any(VEND_W) else ''
os.environ['CASMI_VEND_DIR'] = VEND_DIR; os.environ['CASMI_VEND_W'] = ','.join(str(w) for w in VEND_W)
def vend_bonus(vf, nv):
    vf = np.asarray(vf).astype(np.int64); nv = np.asarray(nv).astype(np.float64)
    return (VEND_W[0] * ((vf & 1) > 0) + VEND_W[1] * ((vf & 2) > 0) + VEND_W[2] * ((vf & 16) > 0)
            + VEND_W[3] * np.log1p(nv))
print('v30 CFG', CFG)
