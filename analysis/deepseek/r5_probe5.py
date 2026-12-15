import os, psutil
print("cpus", os.cpu_count())
print("mem GB", psutil.virtual_memory().total / 1e9)
import torch
print("torch threads", torch.get_num_threads())
