import math
import torch
from torch import nn
from torch import optim
import matplotlib.pyplot as plt
from torch.nn.functional import leaky_relu


#! Training data:
#^ x data
inputs = torch.arange(0, 4*torch.pi, 0.1) # Range of x values
inputs_flatten = torch.flatten(inputs) # Flattened

def multi_wave_function(inputs):
    x = torch.as_tensor(inputs)
    return torch.sin(x/2) + torch.cos(x) + torch.sin(5*x)


#^ chaos training set
mw_inputs = torch.stack([multi_wave_function(inputs_flatten + i*0.1) for i in range(0, 39, 1)], dim=1)
target_vals = torch.unsqueeze(multi_wave_function(inputs_flatten + 3.9),1)


#* Initialize network
class mw_prediction_model(nn.Module):

    def __init__(self):
        super().__init__()
        torch.manual_seed(52)
        self.leaky_stack = nn.Sequential(
            nn.Linear(39, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        output = self.leaky_stack(x)
        return output

mw_model = mw_prediction_model()


#* Training
epochs = 5000
loss_threshold = 0.000001
loss_fn = nn.MSELoss()
optimizer = optim.Adam(params=mw_model.parameters(), lr=0.0001, weight_decay=0)

for steps in range(epochs):

    #^ Prediction made
    y_preds = mw_model.forward(mw_inputs)

    #^ Calculates the loss
    loss_out = loss_fn(y_preds, target_vals)
    optimizer.zero_grad()

    #^ Adjusts weights according to calculated gradients from the loss.
    loss_out.backward()
    optimizer.step()

    if steps % 1000 == 0:
        print(f"Loss is {loss_out}")

    if loss_out <= loss_threshold:
        print(f"Loss threshold reach in '{steps}' epochs ==> Loss: {loss_out}")
        break


#* Run network with a roll out
x_pred_vals = torch.arange(0, 8*torch.pi, 0.1)

def trained_model_run():
    y_points = [multi_wave_function(i*0.1).item() for i in range(0, 39, 1)]

    for i in range(0, len(x_pred_vals)-39):
        inputs = torch.reshape(torch.tensor(y_points[i:i+39]), (1, 39))
        y_points.append(mw_model.forward(inputs).item())
    
    return y_points


#^ Plot data
with torch.inference_mode(): # Gets rid of attached gradients
    x = x_pred_vals
    y = trained_model_run()
    y_o = multi_wave_function(x)

    # plot
    fig, ax = plt.subplots()

    ax.plot(x, y, linewidth=2.0)
    ax.plot(x, y_o, linewidth=2.0)

    plt.show()
