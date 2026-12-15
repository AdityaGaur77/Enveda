import json
import sys
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

sys.stdout.reconfigure(encoding="utf-8")
api = KaggleApi()
api.authenticate()
token = None
all_files = []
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
        print("PAGE", page, "files", len(files), "token", bool(response.next_page_token))
        for item in files:
            name = item.file_name
            all_files.append(name)
            if any(token in name.lower() for token in ("npx", "npf", "e180x", "score", "prob")):
                print("MATCH", name, item.url)
        token = response.next_page_token
        if not token:
            break
print("TOTAL", len(all_files))
print(json.dumps(sorted(all_files), indent=2))
