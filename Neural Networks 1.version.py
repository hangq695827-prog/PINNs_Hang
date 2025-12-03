import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt



def vee(skew):
    return np.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], axis=-1)


def so3_log_vee(C, eps=1e-12):
    """
    Input: C (...,3,3)
    Output: w (...,3) = vee(log C)
    """
    skew = C - np.swapaxes(C, -1, -2)  # calculate 𝐶-𝐶⊤ so we can get skew symmetric matrix
    s = vee(skew)  # (...,3) we use vee operator to get vector from skew symmetric matrix s=||skew||
    sin_th = 0.5 * np.linalg.norm(s, axis=-1)  # |sinθ|=||s||/2
    cos_th = (np.trace(C, axis1=-2, axis2=-1) - 1.0) * 0.5#cosθ=（trC-1）/2
    th = np.arctan2(sin_th, np.clip(cos_th, -1.0, 1.0))  # get θ∈[0,π] from atan2
    denom = 2.0 * np.maximum(sin_th, eps)  # if sinθ=0，use eps to  replace it
    factor = th / denom  # ∨(logC)=（θ/2*denom）s,if sinθ=0,denom=eps,otherwise denom is sinθ

    factor = np.where(sin_th < 1e-6, 0.5, factor)
    return factor[..., None] * s
def hat(omega: np.ndarray) -> np.ndarray:
    """
     R^3 vector omega = [wx, wy, wz] → omega_hat.
    """
    omega = np.asarray(omega, dtype=float)
    if omega.shape == (3,):  # that's how hat operator defined
        wx, wy, wz = omega
        return np.array([[0, -wz, wy],
                         [wz, 0, -wx],
                         [-wy, wx, 0]], dtype=float)
     #in our project ,ω.shape should be (n,3),
    # so the following code is to make sure ω with dimension(n,3) rather (3)
    if omega.shape[-1] != 3:
        raise ValueError(f"`omega` dimension error：{omega.shape}")
    wx = omega[..., 0]
    wy = omega[..., 1]
    wz = omega[..., 2]
    zeros = np.zeros_like(wx)
    W = np.stack([
        np.stack([zeros, -wz, wy], axis=-1),
        np.stack([wz, zeros, -wx], axis=-1),
        np.stack([-wy, wx, zeros], axis=-1),
    ], axis=-2)
    return W
def _taylor_sinc(x):
    """
     sinc(x) = sin(x)/x.
     1 - x^2/6 + x^4/120 - x^6/5040
    """
    x2 = x*x
    return 1 - x2/6 + x2*x2/120 - x2*x2*x2/5040

def _taylor_one_minus_cos_over_x2(x):
    """
   (1 - cos x)/x^2.
     1/2 - x^2/24 + x^4/720
    """
    x2 = x*x
    return 0.5 - x2/24 + x2*x2/720

def so3_exp_from_vec(omega: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    : omega ∈ R^3
    : R = exp(hat(omega)) ∈ SO(3)

    """
    theta = np.linalg.norm(omega, axis=-1)
    #θ = ‖ω‖：calculate angular distance of Input so3

    #  W & W^2: (...,3,3)
    W = hat(omega)  # (...,3,3)
    W2 = np.matmul(W, W)  # matmul=Matrix multiply

    #  I，(...,3,3)
    I = np.eye(3, dtype=float)#define an Identity matrix
    I = np.broadcast_to(I, W.shape)#extend it into shape(W.shape)

    # A = sinθ/θ, B = (1-cosθ)/θ^2
    small = (theta < eps)
    safe_theta = np.where(small, 1.0, theta)#safety method to avoid numbers/0:
                                            # if θ<eps,safe_theta=eps,otherwise safe_theta=theta

    A_exact = np.sin(safe_theta) / safe_theta
    B_exact = (1 - np.cos(safe_theta)) / (safe_theta * safe_theta)

    A = np.where(small, _taylor_sinc(theta), A_exact)
    B = np.where(small, _taylor_one_minus_cos_over_x2(theta), B_exact)

    #when angular is too small use taylor to make sure good result when trying to avoid numbers/0
    A = A[..., None, None]
    B = B[..., None, None]#extend A&B shape in order to calculate with W&W2

    R = I + A * W + B * W2

    return R
def Angular_distance(omega1,omega2):
    T1 = so3_exp_from_vec(omega1)
    T2 = so3_exp_from_vec(omega2)

    A_err = []
    for T1, T2 in zip(T1, T2):
        R_rel = T1.T @ T2
        omega_vec = so3_log_vee(R_rel)
        A_err.append(np.linalg.norm(omega_vec))
    A_err = np.array(A_err)

    return A_err
# Data load & initialize settings
data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()
lam = data["forces"]       # shape: (n, 4)
r_OP = data["r_OP"]         # shape: (n, 3)
n = lam.shape[0]
A_IB = data["A_IB"]


psi_ori=so3_log_vee(A_IB,eps=1e-6)
epoch=200
lam_torch=torch.tensor(lam, dtype=torch.float64)
r_OP_torch=torch.tensor(r_OP, dtype=torch.float64)
psi_torch=torch.tensor(psi_ori, dtype=torch.float64)
dataset_r_OP=TensorDataset(lam_torch,r_OP_torch)#set batch
dataloader_r_OP = DataLoader(dataset_r_OP, batch_size=512, shuffle=True)
dataset_psi=TensorDataset(lam_torch,psi_torch)
dataloader_psi=DataLoader(dataset_psi, batch_size=512, shuffle=True)
in_dim=4
out_dim=3
hidden_dim = [32, 16, 8]
k=1

class NormalNeuralNetworks(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, activation=nn.Tanh):
        super().__init__()#initialize nn.module
        layers = []# generate a list to store layers
        last_dim = in_dim# next input dim=last out dim
        for h in hidden_dim:#hidden layers:for each hidden layer:
            layers.append(nn.Linear(last_dim, h))#Wx+b
            layers.append(activation())#y=act(Wx+b)
            last_dim = h#update last layer dim for using in next layer
        layers.append(nn.Linear(last_dim, out_dim))#output layer:linear and identity act_func
        self.net = nn.Sequential(*layers)#pack layers(list) to self。net to execute module
    def forward(self, in_x):
        return self.net(in_x)
for k in range(30):
    model = NormalNeuralNetworks(in_dim, hidden_dim, out_dim).double()
    loss_func = nn.MSELoss()#here choose loss func
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)#use adam optimizer
#start training NN r_OP
    for epoch in range(1,epoch+1):
        model.train()#turn to train model
        running_loss = 0#for store running loss in every epoch 1
        for lam_torch,r_OP_torch in dataloader_r_OP:#a method to train with all our datas
            optimizer.zero_grad()#ini gradient
            pred_r_OP = model(lam_torch)#forward NN
            loss_r_OP = loss_func(pred_r_OP, r_OP_torch)#calculate loss
            loss_r_OP.backward()#calculate derivative to update gradient
            optimizer.step()# update parameters
            running_loss += loss_r_OP.item() * lam_torch.size(0)#add running loss
        poch_loss = running_loss / len(dataset_r_OP)#calculate running loss in every epoch 2
    lam_all_torch = torch.tensor(lam, dtype=torch.float64)#1.
    model.eval()# turn into evaluation model(standard form)
    with torch.no_grad():#here no training ,just get predicted data,so ini grad
        r_NN_torch = model(lam_all_torch)#2.
    r_NN = r_NN_torch.cpu().numpy()#3.:these 3 codes are used for outputting full dim r_NN to compare with r_OP
    #start NN psi(not yet)











    err_r_OP=max_abs_diff = np.max(np.abs(r_NN - r_OP))
    print("max.Eucl Error with r_NN and r_OP",err_r_OP)


#let's plot
def plot_error(originals,errors,title='should put title here',cbar_label='set colorbar title here'):
    errors = np.asarray(errors, dtype=float).ravel()
    vmin=min(errors)
    vmax=max(errors)
    fig=plt.figure()
    ax=fig.add_subplot(111,projection='3d')
    sc=ax.scatter(originals[:,0],originals[:,1],originals[:,2],c=errors,cmap='RdYlGn_r',vmin=vmin,vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel('x/mm')
    ax.set_ylabel('y/mm')
    ax.set_zlabel('z/mm')

    cbar=fig.colorbar(sc,orientation='horizontal',shrink=0.8,pad=0.15)
    cbar.set_label(cbar_label)
    plt.tight_layout()
    plt.show()

#plot
#plot_error(r_OP,err_r_OP,title='displacement error distribution with NN',cbar_label='displacement error/mm')


