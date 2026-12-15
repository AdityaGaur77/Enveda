import json
import numpy as np
import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ["analog_deployed_w4.json", "an_cold_enveda.json", "an_cold2.json"]:
    j = json.loads((W / name).read_text())
    df = pd.DataFrame(j["rows"])
    print("==", name, df.shape, "nb", j.get("nb"), "pow", j.get("pow"))
    print(" metrics rank_amax top1/top5/top25",
          (df.rank_amax <= 1).mean(), (df.rank_amax <= 5).mean(), (df.rank_amax <= 25).mean(),
          "base rank_model top1/top5/top25",
          (df.rank_model <= 1).mean(), (df.rank_model <= 5).mean(), (df.rank_model <= 25).mean())
    print(" n_analog dist", df.n_analog.value_counts().sort_index().to_dict())
    print(" top1cos quantiles", df.truth_top1_modcos.quantile([0, .25, .5, .75, .9, 1]).round(3).to_dict())
    print(" rank_amax dist", df.rank_amax.value_counts().sort_index().head(10).to_dict())
    print(" mrr5_merge rank_amax", j["mrr5_merge"].get("rank_amax"))
    print()
