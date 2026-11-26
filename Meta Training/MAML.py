from curses import KEY_MARK
import math
import torch
from torch import nn, unsqueeze
from torch import optim
import matplotlib.pyplot as plt
from torch.nn.functional import leaky_relu
from learning_model import sine_nn



#^ Mini Model Trainings



class model_init:

    def __init__(self, model_shift):
        input_vals = torch.arange(0, 4*torch.pi, 0.1)

        def z_scaling(x):
            return ((x)-torch.mean(input_vals))/torch.std(input_vals, 0)

        #^ Model values
        self.mod_inputs = torch.unsqueeze(z_scaling(input_vals), 1)
        self.targets = torch.unsqueeze(torch.sin(input_vals)*model_shift, 1)
        self.track_loss = False

    def train(self, ep=10, lr=0.01):
        new_model = sine_nn()
        epochs = ep
        loss_threshold = lr
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(params=new_model.parameters(), lr=0.0005, weight_decay=0)

        #^ Initialized Model values:
        inputs = self.mod_inputs
        target = self.targets

        #^ Log loss
        loss_log = []

        for steps in range(epochs):

            #^ Prediction made
            y_preds = new_model.forward(inputs)

            #^ Calculates the loss
            loss_out = loss_fn(y_preds, target)
            optimizer.zero_grad()

            #^ Adjusts weights according to calculated gradients from the loss.
            loss_out.backward()
            optimizer.step()

            if steps % 1000 == 0:
                print(f"Loss is {loss_out}")
                if self.track_loss:
                    loss_log.append(loss_out)

            if loss_out <= loss_threshold:
                print(f"Loss threshold reach in '{steps}' epochs ==> Loss: {loss_out}")
                loss_log.append(loss_out)
                break

        if self.track_loss:
            return loss_log
        return loss_log


class meta_trainer(model_init):

    def __init__(self, loss):
        self.mod_inputs = loss
        self.targets = 0
        self.track_loss = True

#^ Models with shifts
model1_5 = model_init(1.5)
model3 = model_init(3)
model4_5 = model_init(4.5)

#* Output of network
cum_loss = (model1_5.train() + model3.train() + model4_5.train())

meta_mod = meta_trainer(cum_loss)

loss_log = meta_mod.train(50000, 0.0001)


#^ Graph meta loss
with torch.inference_mode(): # Gets rid of attached gradients
    x = torch.linspace(0, 5000, 1000)
    y = loss_log

    # plot
    fig, ax = plt.subplots()

    ax.plot(x, y, linewidth=2.0)

    plt.show()
