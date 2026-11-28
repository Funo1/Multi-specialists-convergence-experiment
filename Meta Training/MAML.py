import torch
from torch import nn, unsqueeze
from torch import optim
import matplotlib.pyplot as plt
from torch.nn.functional import leaky_relu
from learning_model import sine_nn


#^ Mini Model ings

class model_init:

    def __init__(self, model_shift, meta_model):
        input_vals = torch.arange(0, 4*torch.pi, 0.001)

        def z_scaling(x):
            return ((x)-torch.mean(input_vals))/torch.std(input_vals, 0)

        #^ Model values
        self.mod_inputs = torch.unsqueeze(z_scaling(input_vals), 1)
        self.targets = torch.unsqueeze(torch.sin(input_vals*model_shift) + torch.sin(input_vals*model_shift*1.5), 1)
        self.new_model = sine_nn()
        self.meta_ref = meta_model
        self.name_model = f"Model Shift {model_shift} Beta"


    def practice(self, ep=10, lr=0.005):
        loss_fn = nn.L1Loss()
        optimizer = optim.SGD(lr=lr, params=self.new_model.parameters(), momentum=0, weight_decay=0)

        #^ Initialized Model values:
        inputs = self.mod_inputs
        target = self.targets

        #* What Weights
        self.new_model.load_state_dict(self.meta_ref.state_dict())

        for _ in range(ep):
            #^ Prediction made
            y_preds = self.new_model(inputs)

            #^ Calculates the loss
            loss_out = loss_fn(y_preds, target)
            optimizer.zero_grad(set_to_none=False)

            #^ Adjusts weights according to calculated gradients from the loss.
            loss_out.backward()
            optimizer.step()

        y_preds = self.new_model(inputs)
        loss_out = loss_fn(y_preds, target)
        optimizer.zero_grad(set_to_none=False)
        loss_out.backward()
        print(f"Final Gradients of {self.name_model}:\n{loss_out}")

        return loss_out


#& Meta training loop

def meta_training(ep=200, lr=0.01):
    meta_mod = sine_nn() # Keep it local or Alex will lose it lol
    print(f"Model Parameters BEFORE: \n{meta_mod.leaky_stack[0].weight}")
    optimizer = optim.Adam(params=meta_mod.parameters(), lr=lr, weight_decay=0)
    losses = []

    #* Meta weights continuously learn from multiple rounds of training on tasks
    for _ in range(ep):
        optimizer.zero_grad(set_to_none=False)
        model1 = model_init(1.5, meta_mod)
        model2 = model_init(3, meta_mod)
        model3 = model_init(4.5, meta_mod)

        l1 = model1.practice()
        l2 = model2.practice()
        l3 = model3.practice()

        losses.append(l2.item() + l3.item() + l1.item())

        #^ Sums the gradients from tasks and applies them to the meta gradient
        for p1_5, p3, p4_5, pmeta in zip(
            model1.new_model.parameters(),
            model2.new_model.parameters(),
            model3.new_model.parameters(),
            meta_mod.parameters(),
        ):
            grad_sum = p1_5.grad + p3.grad + p4_5.grad
            if pmeta.grad is not None:
                pmeta.grad += grad_sum
            else:
                pmeta.grad = grad_sum.clone()
        #^ Nudges meta weights according the learned data from tasks
        optimizer.step()
    return [meta_mod, losses]



final_results = meta_training(200, 0.01)
print(f"Model Parameters AFTER: \n{final_results[0].leaky_stack[0].weight}")

torch.save(final_results[0].state_dict(), "/Users/admin/Desktop/Code/Artificial Intellegence/Specialists/Meta Training/ligo_pinn_weights.pt")


#^ Graph meta loss
with torch.inference_mode(): # Gets rid of attached gradients
    dest = "/Users/admin/Desktop/Code/Artificial Intellegence/Specialists/Ligo Results/lower beta/0.001 sine"
    seed = 108
    y = final_results[1]
    x = range(len(y))

    # plot
    fig, ax = plt.subplots()
    ax.set_title("Meta loss")
    ax.plot(x, y, linewidth=2.0)

    plt.savefig(f"{dest}/Meta Loss {seed}.png")
