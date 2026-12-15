**e160 + analog neighbours 12** — jnliang's 0.526 e160 (STRAT + KEEP1 + 6-scorer H1N1 fusion) with one change: analog channel TOP_NEIGHBOURS 8 -> 12 (yunlong's v111 knob, +0.001 on three bases). Everything else unchanged.

# CASMI26 V66AG reproduction

This version credits José Pedro Solano's [V66AG V1](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag?scriptVersionId=376615142), whose exact source earned 0.517. The analog code and LightGBM weights are copied byte for byte from that same notebook's [public Output](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag/output?scriptVersionId=376615142). The original inference and ranking settings are retained. Large cells are packed losslessly for the source-size limit. The public commit is a format and runtime check. The competition generates predictions again on the scored input.
