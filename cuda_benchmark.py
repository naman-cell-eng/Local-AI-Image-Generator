import torch
import time

device = torch.device("cuda")

x = torch.rand(5000, 5000, device=device)

start = time.time()
y = torch.matmul(x, x)
torch.cuda.synchronize()

print("Completed on:", device)
print("Time:", time.time() - start)