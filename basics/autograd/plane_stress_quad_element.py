import torch
from torch.autograd import grad

import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

#shape functions for bilinear quadrilateral element
N1 = lambda xi, eta : 0.25*(1-xi)*(1-eta)
N2 = lambda xi, eta : 0.25*(1+xi)*(1-eta)
N3 = lambda xi, eta : 0.25*(1+xi)*(1+eta)
N4 = lambda xi, eta : 0.25*(1-xi)*(1+eta)

#nodal displacements
U = [0., 1., 2., 1.]
V = [0., 0., 0.5, 0.8]
u = lambda xi, eta : N1(xi,eta)*U[0] + N2(xi,eta)*U[1] + N3(xi,eta)*U[2] + N4(xi,eta)*U[3]
v = lambda xi, eta : N1(xi,eta)*V[0] + N2(xi,eta)*V[1] + N3(xi,eta)*V[2] + N4(xi,eta)*V[3]

#sampling
nx = 5
ny = 5

x = torch.linspace(-1,1,nx,requires_grad=True)
y = torch.linspace(-1,1,ny,requires_grad=True)
x, y = torch.meshgrid(x, y, indexing='ij')

#displacement
d = torch.cat((u(x,y).unsqueeze(0),v(x,y).unsqueeze(0)),0)
 
#gradient computation
dd_dx = torch.zeros((2,2,nx,ny))
dd_dx[0,0] = grad(d[0], x, torch.ones_like(x), create_graph=True, retain_graph=True)[0]
dd_dx[0,1] = grad(d[0], y, torch.ones_like(y), create_graph=True, retain_graph=True)[0]
dd_dx[1,0] = grad(d[1], x, torch.ones_like(x), create_graph=True, retain_graph=True)[0]
dd_dx[1,1] = grad(d[1], y, torch.ones_like(y), create_graph=True, retain_graph=True)[0]

#strain 
eps = 0.5*(dd_dx + dd_dx.permute((1,0,2,3)))
#eps = 0.5*(dd_dx + dd_dx.t())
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

#equilibrium
dsig11_dx = grad(sig[0,0], x, torch.ones_like(x), create_graph=True, retain_graph=True)[0]
dsig12_dy = grad(sig[0,1], y, torch.ones_like(y), create_graph=True, retain_graph=True)[0]
dsig21_dx = grad(sig[1,0], x, torch.ones_like(x), create_graph=True, retain_graph=True)[0]
dsig22_dy = grad(sig[1,1], y, torch.ones_like(y), create_graph=True, retain_graph=True)[0]

f = torch.zeros((2,nx,ny))
f[0] = -dsig11_dx - dsig12_dy
f[1] = -dsig21_dx - dsig22_dy

import matplotlib.pyplot as plt
fig = plt.figure(figsize=(8,8))
ax = [fig.add_subplot(5,2,i+1) for i in range(10)]

title = ["$u$","$v$",r"$-(\nabla \sigma)_{1}$",r"$-(\nabla \sigma)_{2}$",r"$\epsilon_{11}$",r"$\sigma_{11}$",
          r"$\epsilon_{22}$",r"$\sigma_{22}$",r"$\epsilon_{12}$",r"$\sigma_{12}$"]
data = [d[0],d[1],f[0],f[1],eps[0,0],sig[0,0],eps[1,1],sig[1,1],eps[0,1],sig[0,1]]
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
