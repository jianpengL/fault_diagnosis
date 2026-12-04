import torch
print(torch.cuda.is_available()) # 是否识别cuda gpu
print(torch.cuda.get_device_name(0)) # 0号GPU型号
print(torch.cuda.get_device_properties(0).total_memory / 1024**3) # 显存GB
