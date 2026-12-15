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
    FINAL_POP_LAM=0.0,                # v31: popularity as a third re-scorer of same-formula groups in the final list
)
POP_LAM, POP_UNION = CFG['POP_LAM'], CFG['POP_UNION']
os.environ['CASMI_POP_LAM'] = str(POP_LAM); os.environ['CASMI_POP_UNION'] = str(POP_UNION)
LIB_TAU, REL_TH = CFG['LIB_TAU'], CFG['REL_TH']
TOPN, ICE_LAM, ICE_BUDGET = CFG['TOPN'], CFG['ICE_LAM'], CFG['ICE_BUDGET']
print('v30 CFG', CFG)
