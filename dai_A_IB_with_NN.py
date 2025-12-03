import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor

from mymath import Log_SO3, angular_distance

# 1) load data
data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()
la_ts = data["forces"]  # shape: (n, 4)
r_OPs = data["r_OP"]  # shape: (n, 3)
A_IBs = data["A_IB"]

n = la_ts.shape[0]
degree = 2

psi_IBs = np.array([Log_SO3(A) for A in A_IBs])

# normalize the input data
scaler = StandardScaler()
la_t_n = scaler.fit_transform(la_ts)

for degree in range(2, 9):
    # 2) polynomial feature mapping
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    la_t_poly = poly.fit_transform(la_t_n)

    # 3) poly feature+lin reg=poly reg
    model_sk = MultiOutputRegressor(Ridge(alpha=0))
    model_sk.fit(la_t_poly, psi_IBs)
    psi_IB_pred = model_sk.predict(la_t_poly)

    # 4) NN:single + Identity acti func

    # PLUS A VECTOR 1 AT THE end of f_poly to avoid writing bias ,so it looks concise R_HAT=X_aug.THETA
    # extended polynomial features
    la_t_poly_ext = np.hstack([la_t_poly, np.ones((n, 1))])  # (n, p+1)
    # print(F_aug[16])
    # Theta = argmin ||X_aug Theta - R||_2
    # np.linalg.lstsq  (p+1, 3)
    Theta, *_ = np.linalg.lstsq(la_t_poly_ext, psi_IBs, rcond=None)
    W = Theta[:-1, :].T  # (3, p)  — weight(out_features, in_features)
    b = Theta[-1, :]  # (3,)    — bias

    # 5)
    in_features = la_t_poly.shape[1]
    out_features = 3  # set dimension of input%output
    model_th = torch.nn.Linear(in_features, out_features, bias=True).double()

    with torch.no_grad():
        # PyTorch weight shape = (out_features, in_features)
        model_th.weight.copy_(
            torch.tensor(W, dtype=torch.float64)
        )  # set our weight and bias into nn
        model_th.bias.copy_(torch.tensor(b, dtype=torch.float64))

    # 6) forward NN  omega_NN
    tensor_la_t_poly = torch.tensor(la_t_poly, dtype=torch.float64)
    psi_IB_NN_t = model_th(tensor_la_t_poly)  # (n,3)
    psi_IB_NN = psi_IB_NN_t.detach().cpu().numpy()

    # 7) Estimation
    relative_angles_sk = np.array(
        [angular_distance(p1, p2) for p1, p2 in zip(psi_IB_pred, psi_IBs)]
    )
    relative_angles_th = np.array(
        [angular_distance(p1, p2) for p1, p2 in zip(psi_IB_NN, psi_IBs)]
    )
    # max_abs_diff = np.max(np.abs(psi_IBs - psi_IB_pred))
    max_abs_Reg = np.max(relative_angles_sk)
    max_abs_NN = np.max(relative_angles_th)

    print(
        "————————————————————————————————————————————————————————————————————————————————————————————————————————————————"
    )
    # print("let's see just the number differences", max_abs_diff)
    print("Degree:", degree)
    print("  Number of polynomial features:", la_t_poly.shape[1])
    print("  It's the same?:", np.allclose(psi_IB_NN, psi_IB_pred))
    print("  Sklearn:")
    print("  \tMean rel. angle (deg)", np.mean(relative_angles_sk) * 180 / np.pi)
    print("  \tMax. rel. angle (deg)", np.max(relative_angles_sk) * 180 / np.pi)
    print("  Torch:")
    print("  \tMean rel. angle (deg)", np.mean(relative_angles_th) * 180 / np.pi)
    print("  \tMax. rel. angle (deg)", np.max(relative_angles_th) * 180 / np.pi)
    print(
        "————————————————————————————————————————————————————————————————————————————————————————————————————————————————"
    )
