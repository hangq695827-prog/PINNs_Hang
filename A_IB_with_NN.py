import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor


def vee(skew):
    return np.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], axis=-1)


def so3_log_vee(C, eps=1e-12):
    """
    Input: C (...,3,3)
    Output: w (...,3) = vee(log C)
    """
    skew = C - np.swapaxes(
        C, -1, -2
    )  # calculate 𝐶-𝐶⊤ so we can get skew symmetric matrix
    s = vee(
        skew
    )  # (...,3) we use vee operator to get vector from skew symmetric matrix s=||skew||
    sin_th = 0.5 * np.linalg.norm(s, axis=-1)  # |sinθ|=||s||/2
    cos_th = (np.trace(C, axis1=-2, axis2=-1) - 1.0) * 0.5  # cosθ=（trC-1）/2
    th = np.arctan2(sin_th, np.clip(cos_th, -1.0, 1.0))  # get θ∈[0,π] from atan2
    denom = 2.0 * np.maximum(sin_th, eps)  # if sinθ=0，use eps to  replace it
    factor = (
        th / denom
    )  # ∨(logC)=（θ/2*denom）s,if sinθ=0,denom=eps,otherwise denom is sinθ

    factor = np.where(sin_th < 1e-6, 0.5, factor)
    return factor[..., None] * s


def hat(omega: np.ndarray) -> np.ndarray:
    """
    R^3 vector omega = [wx, wy, wz] → omega_hat.
    """
    omega = np.asarray(omega, dtype=float)
    if omega.shape == (3,):  # that's how hat operator defined
        wx, wy, wz = omega
        return np.array([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]], dtype=float)
    # in our project ,ω.shape should be (n,3),
    # so the following code is to make sure ω with dimension(n,3) rather (3)
    if omega.shape[-1] != 3:
        raise ValueError(f"`omega` dimension error：{omega.shape}")
    wx = omega[..., 0]
    wy = omega[..., 1]
    wz = omega[..., 2]
    zeros = np.zeros_like(wx)
    W = np.stack(
        [
            np.stack([zeros, -wz, wy], axis=-1),
            np.stack([wz, zeros, -wx], axis=-1),
            np.stack([-wy, wx, zeros], axis=-1),
        ],
        axis=-2,
    )
    return W


def _taylor_sinc(x):
    """
    sinc(x) = sin(x)/x.
    1 - x^2/6 + x^4/120 - x^6/5040
    """
    x2 = x * x
    return 1 - x2 / 6 + x2 * x2 / 120 - x2 * x2 * x2 / 5040


def _taylor_one_minus_cos_over_x2(x):
    """
    (1 - cos x)/x^2.
      1/2 - x^2/24 + x^4/720
    """
    x2 = x * x
    return 0.5 - x2 / 24 + x2 * x2 / 720


def so3_exp_from_vec(omega: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    : omega ∈ R^3
    : R = exp(hat(omega)) ∈ SO(3)

    """
    theta = np.linalg.norm(omega, axis=-1)
    # θ = ‖ω‖：calculate angular distance of Input so3

    #  W & W^2: (...,3,3)
    W = hat(omega)  # (...,3,3)
    W2 = np.matmul(W, W)  # matmul=Matrix multiply

    #  I，(...,3,3)
    I = np.eye(3, dtype=float)  # define an Identity matrix
    I = np.broadcast_to(I, W.shape)  # extend it into shape(W.shape)

    # A = sinθ/θ, B = (1-cosθ)/θ^2
    small = theta < eps
    safe_theta = np.where(small, 1.0, theta)  # safety method to avoid numbers/0:
    # if θ<eps,safe_theta=eps,otherwise safe_theta=theta

    A_exact = np.sin(safe_theta) / safe_theta
    B_exact = (1 - np.cos(safe_theta)) / (safe_theta * safe_theta)

    A = np.where(small, _taylor_sinc(theta), A_exact)
    B = np.where(small, _taylor_one_minus_cos_over_x2(theta), B_exact)

    # when angular is too small use taylor to make sure good result when trying to avoid numbers/0
    A = A[..., None, None]
    B = B[..., None, None]  # extend A&B shape in order to calculate with W&W2

    R = I + A * W + B * W2

    return R


def Angular_distance(omega1, omega2):
    T1 = so3_exp_from_vec(omega1)
    T2 = so3_exp_from_vec(omega2)

    A_err = []
    for T1, T2 in zip(T1, T2):
        R_rel = T1.T @ T2
        omega_vec = so3_log_vee(R_rel)
        A_err.append(np.linalg.norm(omega_vec))
    A_err = np.array(A_err)

    return A_err


# test of so3 &SO3
"""omega_list = [
    [-0.214553,  0.502884, -0.853316],
    [ 0.762658, -0.129891,  0.334247],
    [-0.977354, -0.170417, -0.466489],
    [ 0.019982,  0.657485, -0.574931],
    [-0.230316, -0.379448,  0.951626],
    [ 0.884144,  0.575198, -0.050875],
    [-0.688616, -0.013294, -0.247018],
    [ 0.312651, -0.942993,  0.588213],
    [-0.155746,  0.419870, -0.005637],
    [ 0.697384, -0.850413,  0.421990],
]
omega_array = np.array(omega_list, dtype=float)
SO3_TRY=so3_exp_from_vec(omega_array,eps=1e-8)
print(SO3_TRY)
omega_test=so3_log_vee(SO3_TRY,eps=1e-12)
print(np.allclose(omega_array, omega_test))"""
# lets check angular distance
"""wa = np.array([
    [ 0.048813,  0.215189,  0.102763],
    [ 0.044883, -0.076345,  0.145894],
    [-0.062413,  0.391773,  0.463663],
    [-0.116558,  0.291725,  0.028895],
    [ 0.068045,  0.425597, -0.428964],
    [-0.412871, -0.479782,  0.332620],
    [ 0.278157,  0.370012,  0.478618],
    [ 0.299159, -0.038521,  0.280529],
    [-0.381726,  0.139921, -0.356647],
    [ 0.444669,  0.021848, -0.085338],
], dtype=float)

wb = np.array([
    [-0.235444,  0.274234, -0.043850],
    [ 0.068434, -0.481210,  0.117636],
    [ 0.112096,  0.116934,  0.443748],
    [ 0.181820, -0.140492, -0.062968],
    [ 0.197631, -0.439775,  0.166767],
    [ 0.170638, -0.289617, -0.371074],
    [-0.184572, -0.136289,  0.070197],
    [-0.061398,  0.488374, -0.397955],
    [-0.291123, -0.338690,  0.153108],
    [-0.246708, -0.033689, -0.255574],
], dtype=float)
AD=Angular_distance(wa,wb)
print(AD)"""

# 1) load data
data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()
f = data["forces"]  # shape: (n, 4)
r = data["r_OP"]  # shape: (n, 3)
n = f.shape[0]
A_IB = data["A_IB"]
d = 2

for d in [2, 3, 4, 5, 6, 7, 8]:
    # 2) polynomial feature mapping+omega
    scaler = StandardScaler()
    f_scaled = scaler.fit_transform(f)
    poly = PolynomialFeatures(
        degree=d, include_bias=False
    )  # Polynomial Feature mapping
    f_poly = poly.fit_transform(f_scaled)

    # 3) poly feature+lin reg=poly reg
    model = MultiOutputRegressor(Ridge(alpha=0))
    # get omega_pred&A_IB_pred
    omega_ori = so3_log_vee(A_IB)

    model.fit(f_poly, omega_ori)

    omega_pred = model.predict(poly.transform(scaler.transform(f)))

    # 4) NN:single + Identity acti func

    # PLUS A VECTOR 1 AT THE end of f_poly to avoid writing bias ,so it looks concise R_HAT=X_aug.THETA
    F_aug = np.hstack([f_poly, np.ones((n, 1))])  # (n, p+1)
    # print(F_aug[16])
    # Theta = argmin ||X_aug Theta - R||_2
    # np.linalg.lstsq  (p+1, 3)
    Theta, *_ = np.linalg.lstsq(F_aug, omega_ori, rcond=None)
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

    # 6) forward NN  omega_NN
    F_poly_t = torch.tensor(f_poly, dtype=torch.float64)
    omega_NN_t = model(F_poly_t)  # (n,3)
    omega_NN = omega_NN_t.detach().cpu().numpy()

    # 7) Estimation
    max_abs_diff = np.max(np.abs(omega_ori - omega_pred))
    max_abs_Reg = np.max(Angular_distance(omega_pred, omega_ori))
    max_abs_NN = np.max(Angular_distance(omega_ori, omega_NN))

    print(
        "————————————————————————————————————————————————————————————————————————————————————————————————————————————————"
    )
    print("let's see just the number differences", max_abs_diff)
    print("It's the same?:", np.allclose(omega_NN, omega_pred))
    print("Max.Ang dist between omega&omega_pred:", max_abs_Reg)
    print("Max.Ang dist between omega_NN&omega):", max_abs_NN)
    print("with Degree=", d)
    print(
        "————————————————————————————————————————————————————————————————————————————————————————————————————————————————"
    )
