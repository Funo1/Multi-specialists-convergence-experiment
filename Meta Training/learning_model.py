import torch
from torch import nn


#* Initialize network
class sine_nn(nn.Module):

    def __init__(self, meta=False):
        super().__init__()

        if meta:
            torch.manual_seed(52)
            self.leaky_stack = nn.Sequential(
                nn.Linear(1, 64),
                nn.LeakyReLU(),
                nn.Linear(64, 64),
                nn.LeakyReLU(),
                nn.Linear(64, 1),
            )
        else:
            self.leaky_stack = nn.Sequential(
                
            )


    def forward(self, x):
        output = self.leaky_stack(x)
        return output

sine_model = sine_nn()
