import torch
from torch.autograd import grad

#Perceptron 
a = 2.
b = 5.
model = torch.nn.Linear(1,1) #input dimension, output dimension
model.weight.data = torch.tensor([[a]])
model.bias.data = torch.tensor([b])
## the defined perceptron is equivalent to the following function
#model = lambda x : (a*x[:,0] + b).unsqueeze(1)

#sampling
nx = 20
x = torch.linspace(-1,1,nx,requires_grad=True).unsqueeze(1)

#displacement
d = model(x)

#gradient computation
dd_dx = grad(d, x, torch.ones_like(x), create_graph=True, retain_graph=True)[0]

#strain 
eps = dd_dx

#material
E = 210000.

#stress
sig = E*eps

import matplotlib.pyplot as plt
fig, ax = plt.subplots()

ax.plot(x.detach().numpy(),d.detach().numpy(), color='k', label="$u$")
ax.plot(x.detach().numpy(),eps.detach().numpy(), color='k', linestyle='--', label=r"$\\varepsilon$")

ax.legend()
fig.tight_layout()
plt.show()
