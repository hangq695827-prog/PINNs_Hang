import numpy as np
import torch
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 1) load data
data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()
f = data["forces"]  # shape: (n, 4)
r = data["r_OP"]  # shape: (n, 3)
n = f.shape[0]
d = 2

# 2) polynomial feature mapping
for d in [2, 3, 4, 5, 6, 7, 8]:
    poly = PolynomialFeatures(degree=2, include_bias=False)
    f_poly = poly.fit_transform(f)

    # 3) poly feature+lin reg=poly reg
    lin = LinearRegression(fit_intercept=True)
    lin.fit(f_poly, r)
    r_pred = lin.predict(f_poly)

    # 4) NN:single + Identity acti func

    # PLUS A VECTOR 1 AT THE end of f_poly to avoid writing bias ,so it looks concise R_HAT=X_aug.THETA
    F_aug = np.hstack([f_poly, np.ones((n, 1))])  # (n, p+1)
    print(F_aug[16])
    # Theta = argmin ||X_aug Theta - R||_2
    # np.linalg.lstsq  (p+1, 3)
    Theta, *_ = np.linalg.lstsq(F_aug, r, rcond=None)
    W = Theta[:-1, :].T  # (3, p)  — weight(out_features, in_features)
    b = Theta[-1, :]  # (3,)    — bias

    # 5)
    in_features = f_poly.shape[1]
    out_features = 3  # set dimension of input%output
    model = torch.nn.Linear(in_features, out_features, bias=True).double()

    with torch.no_grad():
        # PyTorch weight shape = (out_features, in_features)
        model.weight.copy_(
            torch.tensor(W, dtype=torch.float64)
        )  # set our weight and bias into nn
        model.bias.copy_(torch.tensor(b, dtype=torch.float64))

    # 6) forward NN  r_NN
    F_poly_t = torch.tensor(f_poly, dtype=torch.float64)
    r_NN_t = model(F_poly_t)  # (n,3)
    r_NN = r_NN_t.detach().cpu().numpy()

    # 7) Estimation
    max_abs_diff = np.max(np.abs(r_NN - r_pred))
    max_abs_Reg = np.max(np.abs(r - r_pred))
    max_abs_NN = np.max(np.abs(r_NN - r))

    print("Max.Eucl dist between r_NN&r_pred:", max_abs_diff)
    print("Max.Eucl dist between r&r_pred:", max_abs_Reg)
    print("Max.Eucl dist between r_NN&r):", max_abs_NN)
    print("degree=", d)
    print(
        "————————————————————————————————————————————————————————————————————————————————-"
    )
