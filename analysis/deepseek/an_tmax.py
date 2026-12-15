import json
from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek/work")
for name in ("analog_deployed_w4.json", "an_cold_enveda.json", "an_cold2.json"):
    df = pd.DataFrame(json.loads((W / name).read_text())["rows"])
    act = df[df.n_analog > 0]
    print(name, "truth_tmax among active", act.truth_tmax.min().round(3), act.truth_tmax.median().round(3),
          act.truth_tmax.max().round(3), "n", len(act))
