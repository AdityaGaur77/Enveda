import os

import torch

print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_name", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("cpus", os.cpu_count())
