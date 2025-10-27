import numpy as np
import random
from matplotlib import pyplot as plt
import time

#Normaization parameters
A1 = 0.1
A2 = 0.1
B1 = np.sqrt(1/(2*np.pi)-A1**2)
B2 = np.sqrt(1/(2*np.pi)-A2**2)

# Orbital Wavefunction
def psi_xy(x,y,nx,ny):
    #return (A1*np.exp(-1j*nx*x) + B1*np.exp(1j*nx*x))*(A2*np.exp(-1j*ny*y) + B2*np.exp(1j*ny*y))
    return np.exp(1j*(nx*x+ny*y))

#print(psi_xy(0.5,0.5,1,0))

# 4-electron wavefunction
def wf_total(x1,y1,x2,y2,x3,y3,x4,y4):
    slater_matrix = np.array([[psi_xy(x1,y1,1,0), psi_xy(x2,y2,1,0), psi_xy(x3,y3,1,0), psi_xy(x4,y4,1,0)], \
                            [psi_xy(x1,y1,0,1), psi_xy(x2,y2,0,1), psi_xy(x3,y3,0,1), psi_xy(x4,y4,0,1)], \
                            [psi_xy(x1,y1,-1,0), psi_xy(x2,y2,-1,0), psi_xy(x3,y3,-1,0), psi_xy(x4,y4,-1,0)], \
                            [psi_xy(x1,y1,0,-1), psi_xy(x2,y2,0,-1), psi_xy(x3,y3,0,-1), psi_xy(x4,y4,0,-1)]])
    return np.linalg.det(slater_matrix)

def rel_prob(xs,ys):
    x1,x2,x3,x4 = xs
    y1,y2,y3,y4 = ys
    wf = wf_total(x1,y1,x2,y2,x3,y3,x4,y4)
    return np.real(wf*np.conjugate(wf))

# Gaussian distribution
# def rel_prob(xs,ys):
#     x1,x2,x3,x4 = xs
#     y1,y2,y3,y4 = ys
#     P = np.exp(-(x1-np.pi)**2-(x2-np.pi)**2-(x3-np.pi)**2-(x4-np.pi)**2-(y1-np.pi)**2-(y2-np.pi)**2-(y3-np.pi)**2-(y4-np.pi)**2)
#     return P

#Create new state of 4 positions in periodic grid
def create_R(Ri, eps):
    R_new = [[],[]]
    for i in range(4):
        theta = 2*np.pi*random.random()
        r = eps*random.random()
        R_new[0].append(r*np.cos(theta))
        R_new[1].append(r*np.sin(theta))
        # R_new[0].append(eps*random.random())
        # R_new[1].append(eps*random.random())
        if Ri[0][i] + R_new[0][i] >= 2*np.pi:
            R_new[0][i] -= 2*np.pi
        if Ri[0][i] + R_new[0][i] < 0:
            R_new[0][i] += 2*np.pi
        if Ri[1][i] + R_new[1][i] >= 2*np.pi:
            R_new[1][i] -= 2*np.pi
        if Ri[1][i] + R_new[1][i] < 0:
            R_new[1][i] += 2*np.pi
    return Ri + np.array(R_new)

# R1 = [[2*np.pi-0.01,2*np.pi-0.01,2*np.pi-0.01,2*np.pi-0.01],[2*np.pi-0.01,2*np.pi-0.01,2*np.pi-0.01,2*np.pi-0.01]]
# R2 = create_R(R1,0.1)
# R3 = create_R(R1,0.1)
# fig, ax = plt.subplots(1,1,layout="tight")
# ax.scatter(R1[0], R1[1])
# ax.scatter(R2[0], R2[1])
# ax.scatter(R3[0], R3[1])
# plt.show()

def metropolis(Ri, eps=0.1, N_eq=100, N=1000, lag=1):
    R_init = Ri
    prob_old = rel_prob(Ri[0],Ri[1])
    #Initial warm-up runs
    for i in range(N_eq):
        u = random.random()
        R_aux = create_R(R_init,eps)
        if prob_old == 0: 
            R_new = R_aux
            continue
        prob_new = rel_prob(R_aux[0],R_aux[1])
        if u <= (prob_new/prob_old)**30:
            R_init = R_aux
            prob_old = prob_new
    Rs_x = [R_init[0]]
    Rs_y = [R_init[1]]

    #Taking samples
    accept_rate = 0
    N_count = 0
    i = 0
    R_old = R_init
    while N_count < N:
        i += 1
        R_new = create_R(R_old,eps)
        prob_old = rel_prob(R_old[0],R_old[1])
        prob_new = rel_prob(R_new[0],R_new[1])
        if prob_old == 0: 
            R_old = R_new
            continue
        u = random.random()
        prob_rel = (prob_new/prob_old)**30
        if u <= prob_rel:
            accept_rate += 1
            if i%lag==0:
                Rs_x.append(R_new[0])
                Rs_y.append(R_new[1])
                R_old = R_new
                N_count += 1
    print(f'Acceptance rate = {accept_rate/i:.5f}')
    return (Rs_x,Rs_y)


random.seed(2)
fig, ax = plt.subplots(1,1,layout='tight')
colors = ['black', 'red', 'blue', 'green']

R1 = [[2*np.pi*random.random(),2*np.pi*random.random(),2*np.pi*random.random(),2*np.pi*random.random()],[2*np.pi*random.random(),2*np.pi*random.random(),2*np.pi*random.random(),2*np.pi*random.random()]]
#R1 = [[0,0,0,0],[0,2,4,5]]
ax.plot([0,0,2*np.pi,2*np.pi,0],[0,2*np.pi,2*np.pi,0,0])
start = time.time()
xs,ys = metropolis(R1,eps=0.01,N_eq=50000, N=10000, lag=40)
end = time.time()

print(end-start)

ax.scatter(R1[0],R1[1],s=20,marker='x',color=colors)
# Plot all elements
ax.scatter(xs,ys, s=0.01, color=colors*len(xs)) 
# Plot last element
#ax.scatter(xs[-1:],ys[-1:], s=10, color=colors*len(xs[-1:])) 
plt.savefig("hw7_41.png",format='png',dpi=300,bbox_inches='tight')