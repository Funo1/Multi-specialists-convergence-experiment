import math
import torch
from torch import nn, unsqueeze
from torch import optim
import matplotlib.pyplot as plt
from torch.nn.functional import leaky_relu


#! Training data:
#^ x data
input_vals = torch.arange(0, 4*torch.pi, 0.1)

#^ functions
def multi_wave_function(inputs):
    x = torch.as_tensor(inputs*3)
    return torch.sin(x) + torch.sin(1.5*x)

def z_scaling(x):
    return ((x)-torch.mean(input_vals))/torch.std(input_vals, 0)


#^ chaos training set
mw_inputs = torch.unsqueeze(z_scaling(input_vals), 1)
target_vals = torch.unsqueeze(multi_wave_function(input_vals), 1)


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
mw_model.load_state_dict(torch.load("/Users/admin/Desktop/Code/Artificial Intellegence/Specialists/Weights/9_easy_weights.pt"))

#* Training
epochs = 500000
loss_threshold = 0.0001
loss_fn = nn.MSELoss()
optimizer = optim.Adam(params=mw_model.parameters(), lr=0.0005, weight_decay=0)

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


#* With extrap
unsc_x_pred = torch.arange(0, 4*torch.pi, 0.1)
x_pred_vals = unsqueeze(z_scaling(unsc_x_pred), 1)




#^ Plot data
with torch.inference_mode(): # Gets rid of attached gradients
    x = x_pred_vals
    y = mw_model.forward(x_pred_vals)
    y_o = multi_wave_function(unsc_x_pred)

    # plot
    fig, ax = plt.subplots()

    ax.plot(x, y, linewidth=2.0)
    ax.plot(x, y_o, linewidth=2.0)

    plt.show()