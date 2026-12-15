import psutil
vm = psutil.virtual_memory()
print("total GB", round(vm.total / 1e9, 1), "available GB", round(vm.available / 1e9, 1), "used %", vm.percent)
sw = psutil.swap_memory()
print("swap total GB", round(sw.total / 1e9, 1), "used GB", round(sw.used / 1e9, 1))
