import math
import torch
from torch import nn, unsqueeze
from torch import optim
import matplotlib.pyplot as plt
from torch.nn.functional import leaky_relu
import torch.optim.lr_scheduler as lr_scheduler
import config
from pathlib import Path


#! Training data:
#^ x data
input_vals = torch.arange(config.LOWER_LIMIT, config.UPPER_LIMIT, config.FINENESS)

#^ functions
def prediction_function(inputs):
    x = torch.as_tensor(inputs*config.BETA)
    return config.P_FUNC(x)

def z_scaling(x):
    return ((x)-torch.mean(input_vals))/torch.std(input_vals, 0)

mw_inputs = torch.unsqueeze(z_scaling(input_vals), 1)
target_vals = torch.unsqueeze(prediction_function(input_vals), 1)


#* Initialize network
class mw_prediction_model(nn.Module):

    def __init__(self):
        super().__init__()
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

mw_model = mw_prediction_model()
mw_model.load_state_dict(torch.load(f"{config.WEIGHTS_PATH}", weights_only=True))

#* Training
epochs = config.NETWORK_RUN
loss_threshold = 0.0001
loss_fn = nn.L1Loss()
optimizer = optim.Adam(params=mw_model.parameters(), lr=config.NETWORK_LR, weight_decay=0)
cosSch = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=epochs, eta_min=0.0001)
loss_log = []

for steps in range(epochs):

    #^ Prediction made
    y_preds = mw_model.forward(mw_inputs)

    #^ Calculates the loss
    loss_out = loss_fn(y_preds, target_vals)
    optimizer.zero_grad()

    #^ Adjusts weights according to calculated gradients from the loss.
    loss_out.backward()
    optimizer.step()
    cosSch.step()

    if steps % 1000 == 0:
        print(f"Loss is {loss_out}")
        loss_log.append(loss_out)

    if loss_out <= loss_threshold:
        print(f"Loss threshold reach in '{steps}' epochs ==> Loss: {loss_out}")
        break


#* With extrap
unsc_x_pred = torch.arange(0, 4*torch.pi, config.FINENESS)
x_pred_vals = unsqueeze(z_scaling(unsc_x_pred), 1)


#^ Plot data
with torch.inference_mode(): # Gets rid of attached gradients
    dest = Path(f"{config.RESULTS_DIR}/Outputs/Meta")
    dest.mkdir(parents=True, exist_ok=True)
    x = x_pred_vals
    y = mw_model.forward(x_pred_vals)
    y_o = prediction_function(unsc_x_pred)

    # plot
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()

    ax1.set_title("LIGO Initialized Network")
    ax1.plot(x, y, linewidth=2.0)
    ax1.plot(x, y_o, linewidth=2.0)

    graph_path = Path(f"{dest}/Graph/")
    graph_path.mkdir(parents=True, exist_ok=True)
    fig1.savefig(graph_path / f"PRE_GRAPH{config.NAMING_CON}.png")

    yL = loss_log
    xL = range(len(yL))

    ax2.set_title("LIGO Network Loss")
    ax2.plot(xL, yL, linewidth=2.0)
    ax2.set_xlabel("Loss every 1k steps")

    loss_path = Path(f"{dest}/Loss")
    loss_path.mkdir(parents=True, exist_ok=True)
    fig2.savefig(str(loss_path) + f"/PRE_LOSS{config.NAMING_CON}.png")


