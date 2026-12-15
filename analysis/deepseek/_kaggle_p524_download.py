import sys
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out")
WANTED = {
    "submission.csv",
    "submission_pre_e180x.csv",
    "submission_pre_npx.csv",
    "submission_pre_npf.csv",
    "submission_before_vt.csv",
    "submission_pre_aprior.csv",
    "submission_pre_p5tail.csv",
    "submission_pre_fr325.csv",
    "submission_pre_apex_extlib.csv",
    "submission_reference.csv",
    "submission_e004_control.csv",
    "submission_pipeline.log",
    "npx_audit.json",
    "npf_audit.json",
    "uniq_audit.json",
    "vt_lists.json",
}

api = KaggleApi()
api.authenticate()
token = None
found = {}
with api.build_kaggle_client() as kaggle:
    for page in range(20):
        request = ApiListKernelSessionOutputRequest()
        request.user_name = "ditygr"
        request.kernel_slug = "casmi26-p524"
        request.page_size = 200
        if token:
            request.page_token = token
        response = kaggle.kernels.kernels_api_client.list_kernel_session_output(request)
        files = list(response.files or [])
        print("PAGE", page, "files", len(files), flush=True)
        for item in files:
            if item.file_name in WANTED:
                found[item.file_name] = item.url
        token = response.next_page_token
        if not token:
            break

print("FOUND", sorted(found))
for name, url in found.items():
    dest = OUT / name
    resp = requests.get(url, stream=True, timeout=180)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print("SAVED", name, len(resp.content), dest, flush=True)

missing = sorted(WANTED - set(found))
print("MISSING", missing)
