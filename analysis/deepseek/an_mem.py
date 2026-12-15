import psutil
vm = psutil.virtual_memory()
print("total GB", round(vm.total / 2**30, 1), "available GB", round(vm.available / 2**30, 1))
print("cpus", psutil.cpu_count(), "physical", psutil.cpu_count(logical=False))
