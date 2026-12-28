import torch
from torch import nn, unsqueeze
from torch import optim
import matplotlib.pyplot as plt
from torch.nn.functional import leaky_relu
from learning_model import sine_nn
import config
from pathlib import Path


#^ Mini Model ings

class model_init:

    def create_targets(self, shift, inputs):
        return torch.unsqueeze(torch.sin(inputs*shift) + torch.sin(inputs*shift*1.5), 1)

    def __init__(self, model_shift, meta_model):
        #^ Creating input values and standard scaling
        input_vals = torch.arange(config.LOWER_LIMIT, config.UPPER_LIMIT, config.FINENESS)

        def z_scaling(x):
            return ((x)-torch.mean(input_vals))/torch.std(input_vals, 0)

        #^ Model values
        self.mod_inputs = torch.unsqueeze(z_scaling(input_vals), 1)
        self.targets = self.create_targets(model_shift, input_vals)
        self.new_model = sine_nn()
        self.meta_ref = meta_model
        self.model_shift = model_shift
        self.input_vals = input_vals
        self.name_model = f"Model Shift {model_shift} Beta"
        self.opened = 0

    def run_1_ord(self,ep=config.INNER_STEPS, lr=config.INNER_LR):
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

        #* Test set
        y_preds = self.new_model(inputs)
        test_target = self.create_targets(self.model_shift-config.QUERY_SHIFT, self.input_vals)

        loss_out = loss_fn(y_preds, test_target)
        optimizer.zero_grad(set_to_none=False)
        loss_out.backward()
        print(f"Final Gradients of {self.name_model}:\n{loss_out}")

        optimizer.step()
        print(loss_out)

        return loss_out

    def run_2_ord(self, ep=config.INNER_STEPS, lr=config.INNER_LR):
        loss_fn = nn.L1Loss()

        #^ Initialized Model values:
        inputs = self.mod_inputs
        target = self.targets

        #* What Weights
        meta_params = dict(self.meta_ref.named_parameters())

        for _ in range(ep):

            #& NEW 2ND ORDER
            y_preds = torch.func.functional_call(self.meta_ref, meta_params, inputs)
            loss_out = loss_fn(y_preds, target)
            grads = torch.autograd.grad(loss_out, tuple(meta_params.values()), create_graph=True)
            meta_params = {name:(param - lr * g) for (name, param), g in zip(meta_params.items(), grads)}

        #* Test set
        y_preds = torch.func.functional_call(self.new_model, meta_params, inputs)

        test_target = self.create_targets(self.model_shift-config.QUERY_SHIFT, self.input_vals)

        #& Calculates test loss
        loss_out = loss_fn(y_preds, test_target)

        print(f"Final Gradients of {self.name_model}:\n{loss_out}")

        return loss_out

def ord_1_update(nets, meta_mod):
    source_params = [net.new_model.parameters() for net in nets]
    meta_params = meta_mod.parameters()

    for *sources, pmeta in zip(*source_params, meta_params):
        grad_sum = sum([param.grad for param in sources if param.grad is not None])
        if pmeta.grad is not None:
            pmeta.grad += grad_sum
        else:
            pmeta.grad = grad_sum.clone()

def create_task_networks(net):
    '''
        Creates a range of different beta shifted networks
    '''

    return [model_init(beta, net) for beta in config.TASK_BETAS]


def apply_gates(model, opened):
    ''' Sets layers to 0 that are still gated '''
    for i, p in enumerate(model.parameters(), start=1):
        if i/2 > opened:
            p.grad = None

#& Meta training loop
def meta_training(ep=config.OUTER_STEPS, lr=config.OUTER_LR):
    model_init.opened = 0
    meta_mod = sine_nn() # Keep it local or Alex will lose it lol
    print(f"Model Parameters BEFORE: \n{meta_mod.leaky_stack[0].weight}")
    optimizer = optim.Adam(params=meta_mod.parameters(), lr=lr, weight_decay=0)
    losses = []

    #* Meta weights continuously learn from multiple rounds of training on tasks
    for epoch in range(ep):

        gate_incr = [round(config.OUTER_STEPS/config.NO_LAYERS* i) for i in range(config.NO_LAYERS)]
        if epoch in gate_incr: model_init.opened += 1

        optimizer.zero_grad(set_to_none=False)
        networks = create_task_networks(meta_mod)

        network_results = []

        #^ Creates and runs task networks, returning losses
        for execute in networks:
            loss = execute.run_1_ord() if config.SECOND_ORDER == False else execute.run_2_ord()
            losses.append(loss.item())
            network_results.append(loss)


        if config.SECOND_ORDER == False:
            #* Applies the first order gradients to the parameters
            ord_1_update(networks, meta_mod)
        else:
            #* Applies the second oder gradient of the summed loss to the meta model's parameters
            loss_sum = sum(network_results)
            loss_sum.backward()

        if config.GLO:
            apply_gates(meta_mod, model_init.opened)


        #^ Nudges meta weights according the learned data from tasks
        optimizer.step()

    return [meta_mod, losses]



final_results = meta_training(config.OUTER_STEPS, config.OUTER_LR)
print(f"Model Parameters AFTER: \n{final_results[0].leaky_stack[0].weight}")

#~ Save location
weight_path = Path(f"{config.RESULTS_DIR}/weights")
weight_path.mkdir(parents=True, exist_ok=True)
torch.save(final_results[0].state_dict(), weight_path / f"{config.WEIGHTS_NAME}")


#^ Graph meta loss
with torch.inference_mode(): # Gets rid of attached gradients
    y = final_results[1]
    x = range(len(y))

    # plot
    fig, ax = plt.subplots()
    ax.set_title("Meta loss")
    ax.plot(x, y, linewidth=2.0)

    maml_graph_path = Path(f"{config.RESULTS_DIR}/MAML")
    maml_graph_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(maml_graph_path) + f"/MAML_GRAPH{config.NAMING_CON}.png")
