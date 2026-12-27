from pathlib import Path
import torch

RUN_NAME = "CONST_CHECK"
SEED = 108

#* Network Hyperparameters

#^ -- Training Networks --
NETWORK_RUN = 50000
NETWORK_LR = 0.01

FINENESS = 0.01
UPPER_LIMIT = 4*torch.pi
LOWER_LIMIT = 0

BETA = 5
P_FUNC = lambda x: torch.sin(x) + torch.sin(1.5*x)


#^ -- Meta Netorks --
SECOND_ORDER = True
GLO = False

INNER_LR = 0.005
INNER_STEPS = 10

OUTER_LR = 0.01
OUTER_STEPS = 200

# -- Assign meta tasks --
TASK_BETAS = [1.5, 3, 4.5]
QUERY_SHIFT = 0.5


#* File creation conventions

# -- DO NOT TOUCH --
ORDER = "1st" if SECOND_ORDER == False else "2nd"
GATING = "ONLY" if GLO == False else "GLO"

# -- File Locations --
NAMING_CON = f"{RUN_NAME}_seed{SEED}_{ORDER}{GATING}"
RESULTS_DIR = Path(f"../Ligo Results/Meta{ORDER}Order{GATING}")
WEIGHTS_NAME = f"weights_{NAMING_CON}.pt"
WEIGHTS_PATH = RESULTS_DIR / f"weights/{WEIGHTS_NAME}"
