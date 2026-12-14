import torch
from torch.autograd import grad

#Perceptron 
a11 = 2.
a12 = 5.
a21 = 3.
a22 = -5.
b1 = 3.
b2 = 4.
model = torch.nn.Linear(2,2) #input dimension, output dimension
model.weight.data = torch.tensor([[a11, a12],
                                  [a21,a22]])
model.bias.data = torch.tensor([b1, b2])
# the defined perceptron is equivalent to the following function
#model = lambda x : torch.cat(((a11*x[:,0] + a12*x[:,1] + b1).unsqueeze(1),
#                               (a21*x[:,0] + a22*x[:,1] + b2).unsqueeze(1)),1)

#sampling
nx = 20
ny = 30

x = torch.linspace(-1,1,nx,requires_grad=True)
y = torch.linspace(-1,1,ny,requires_grad=True)
x, y = torch.meshgrid(x, y, indexing='ij')

#displacement
d = model(torch.cat((x.flatten().unsqueeze(1),y.flatten().unsqueeze(1)),1))
d = torch.permute(d,(1,0)).reshape((2,nx,ny))


#gradient computation
dd_dx = torch.zeros((2,2,nx,ny))
dd_dx[0,0] = grad(d[0], x, torch.ones_like(x), create_graph=True, retain_graph=True)[0]
dd_dx[0,1] = grad(d[0], y, torch.ones_like(y), create_graph=True, retain_graph=True)[0]
dd_dx[1,0] = grad(d[1], x, torch.ones_like(x), create_graph=True, retain_graph=True)[0]
dd_dx[1,1] = grad(d[1], y, torch.ones_like(y), create_graph=True, retain_graph=True)[0]

#strain 
eps = 0.5*(dd_dx + torch.permute(dd_dx,(1,0,2,3)))

#material tensor (plane stress)
E = 210000.
nu = 0.3

C = torch.zeros((2,2,2,2)) #4th order material tensor
C[0,0,0,0] = 1.
C[0,0,1,1] = nu
C[1,1,0,0] = nu
C[1,1,1,1] = 1.
C[0,1,0,1] = (1.-nu)/2.
C = E/(1.-nu**2)*C

#stress
sig = torch.tensordot(C,eps)

import matplotlib.pyplot as plt
fig = plt.figure(figsize=(8,8))
ax = [fig.add_subplot(4,2,i+1) for i in range(8)]

title = ["$u$","$v$",r"$\epsilon_{11}$",r"$\sigma_{11}$",
          r"$\epsilon_{22}$",r"$\sigma_{22}$",r"$\epsilon_{12}$",r"$\sigma_{12}$"]
data = [d[0],d[1],eps[0,0],sig[0,0],eps[1,1],sig[1,1],eps[0,1],sig[0,1]]
i = 0
for a in ax:
    a.set_xlabel('$x$')
    a.set_ylabel('$y$')
    a.set_aspect('equal')
    cp = a.contourf(x.detach(), y.detach(), data[i].detach(), levels=12, cmap=plt.cm.jet)
    fig.colorbar(cp, ax=a, format='%.3f')
    a.set_title(title[i])
    i+=1
    
fig.tight_layout()
plt.show()
