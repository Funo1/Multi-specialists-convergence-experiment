import torch
from torch import nn
x = torch.tensor([[1.0, 2.0]])
a = nn.Linear(2, 1)
b = nn.Linear(2, 1)
b.zero_grad(set_to_none=False)


opt = torch.optim.SGD(b.parameters(), lr=0.1)

a(x).backward()
print(f"Before: \n{b.weight}")

for pa, pb in zip(a.parameters(), b.parameters()):
    if pb.grad:
        pb.grad + pa.grad
    else:
        pb.grad = pa.grad.clone()
    print("Gradients: \n A: {}\n B: {}".format(pa.grad,  pb.grad))
# [1, 2] [1, 2]  ← a's weight paired with b's weight
# [1]    [1]     ← a's bias paired with b's bias

opt.step()
print(f"After: \n B: {b.weight}")
