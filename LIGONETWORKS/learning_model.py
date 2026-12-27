import torch
from torch import nn
import config

#* Initialize network
class sine_nn(nn.Module):

    def __init__(self):
        super().__init__()
        torch.manual_seed(config.SEED)
        self.leaky_stack = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1),
        )


    def forward(self, x):
        output = self.leaky_stack(x)
        return output

sine_model = sine_nn()
