from math import degrees

import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from scipy.linalg import logm
from matplotlib.colors import LinearSegmentedColormap

data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()

# print(data.keys())
F = data["forces"]
R = data["r_OP"]
LAM = data["r_OP_la"]
A_IB = data["A_IB"]

"""print(A_IB.shape)
print(A_IB[10])
A0_T=A_IB[0].T
M=A0_T @ A_IB[100]
print(M)
logM = logm(M)
print(logM)"""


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


def _predict(model, X):

    return model.predict(X) if hasattr(model, "predict") else model(X)


for Degree in [2, 3, 4, 5, 6, 7, 8, 9]:
    scaler = StandardScaler()
    F_scaled = scaler.fit_transform(F)
    poly = PolynomialFeatures(
        degree=Degree, include_bias=False
    )  # Polynomial Feature mapping
    F_poly = poly.fit_transform(F_scaled)

    # print("F_poly.shape=",F_poly.shape)
    for alpha in [
        0
    ]:  # (using this line code we can know α has no visible effect on max error)!!!!!!

        model = MultiOutputRegressor(Ridge(alpha=alpha))
        # get omega_pred&A_IB_pred
        omega_ori = so3_log_vee(A_IB)
        print(omega_ori.shape)
        print(omega_ori[0])
        model.fit(F_poly, omega_ori)

        omega_pred = model.predict(poly.transform(scaler.transform(F)))
        print(omega_pred.shape)
        print(omega_pred[0])

        A_IB_pred = so3_exp_from_vec(omega_pred)
        # print(A_IB_pred[0])
        # print(A_IB_pred[1])

        """Get R_pred"""
        model.fit(F_poly, R)
        R_pred = model.predict(F_poly)

        # Error Estimate

        # 1)  R
        R_err = np.linalg.norm(R - R_pred, axis=1)  # (N,)

        # 2)  A
        A_err = []
        for A, A_pred in zip(A_IB, A_IB_pred):
            R_rel = A.T @ A_pred
            omega_vec = so3_log_vee(R_rel)
            A_err.append(np.linalg.norm(omega_vec))
        A_err = np.array(A_err)

        # 3) D = R + A
        D = R_err + A_err

        # 4)
        R_min, R_max = np.min(R_err), np.max(R_err)
        A_min, A_max = np.min(A_err), np.max(A_err)
        rng_R = np.abs(R_max - R_min)
        rng_A = np.abs(A_max - A_min)
        # print("————————————————————————————————————————")
        # print("Rmin,Rmax,Amin,Amax,RNG_R,A=",R_min,R_max,A_min,A_max,rng_R,rng_A)

        # 5
        r = np.abs(R_err - R_min) / rng_R
        a = np.abs(A_err - A_min) / rng_A
        e = (r + a) / 2

        # print("R_err", R_err.shape)
        # print("A_err", A_err.shape)
        # print("e shape", e.shape)
        # print("e",e)
        Maxerr = np.max(e)
        # print("rmax,amax=",np.max(r),np.max(a))
        print(",MaxAngularDist=", np.max(A_err), "Degree=", Degree, "alpha=", alpha)
        Maxdist = np.max(R_err)
        """print(",Maxdist=", Maxdist, "D=", Degree, "alpha=", alpha)
        #start analysing λ
        LAM_pred=numerical_jacobian(F_poly, R_pred,model)
        print(",LAM_pred.shape=", LAM_pred.shape)
        print(LAM_pred[0])
        print(LAM_pred[1])
        #try to get function of R_pred&R：R_pred=A_RR·R+b_RR
        reg_R = LinearRegression().fit(R, R_pred)
        print(f"\n=== R_pred with R&F (D={Degree}, alpha={alpha}) ===")


        for i in range(R_pred.shape[1]):
            eq = " + ".join([f"{reg_R.coef_[i, j]:.4f}*R{j + 1}" for j in range(R.shape[1])])
            print(f"R_pred{i + 1} = {eq} + {reg_R.intercept_[i]:.4f}")

        # ② R_pred & F (here we regression again)
        poly_F = PolynomialFeatures(degree=Degree, include_bias=False)
        F_poly2 = poly_F.fit_transform(F)
        reg_F = LinearRegression().fit(F_poly2, R_pred)

        feature_names = poly_F.get_feature_names_out(['F1', 'F2', 'F3', 'F4'])

        for i in range(R_pred.shape[1]):
            eq = " + ".join([f"{reg_F.coef_[i, j]:.4f}*{feature_names[j]}"
                             for j in range(F_poly2.shape[1])])
            #print(f"R_pred{i + 1} = {eq} + {reg_F.intercept_[i]:.4f}")

        # save these matrices
        A_RR = reg_R.coef_
        b_RR = reg_R.intercept_
        A_FF = reg_F.coef_
        b_FF = reg_F.intercept_
        print("A_R=", A_RR)
        print("b_R=", b_RR)
        print("A_F=",A_FF)
        print("b-F=",b_FF)
        #now calculate omega
        reg_w = LinearRegression().fit(omega_ori, omega_pred)
        print(f"\n=== ω with R&F (D={Degree}, alpha={alpha}) ===")

        for i in range(R_pred.shape[1]):
            eq = " + ".join([f"{reg_w.coef_[i, j]:.4f}*R{j + 1}" for j in range(omega_ori.shape[1])])
            #print(f"R_pred{i + 1} = {eq} + {reg_R.intercept_[i]:.4f}")
        reg_F_w = LinearRegression().fit(F_poly2, omega_pred)

        feature_names_w = poly_F.get_feature_names_out(['F1_w', 'F2_w', 'F3_w', 'F4_w'])

        for i in range(omega_pred.shape[1]):
            eq = " + ".join([f"{reg_F_w.coef_[i, j]:.4f}*{feature_names_w[j]}"
                             for j in range(F_poly2.shape[1])])
            # print(f"R_pred{i + 1} = {eq} + {reg_F.intercept_[i]:.4f}")
        A_omega = reg_w.coef_
        b_omega = reg_w.intercept_
        A_omega_F = reg_F_w.coef_
        b_omega_F = reg_F_w.intercept_
        print("A_omega=", A_omega)
        print("b_omega=", b_omega)
        print("A_omega_F=", A_omega_F)
        print("b_omega_F=", b_omega_F)
"""

# lets

# plot
"""vmin=np.min(A_err)
vmax=np.max(A_err)

colors = ["green", "yellow", "red"]
cmap = LinearSegmentedColormap.from_list("gyr", colors, N=256)
def plot_3d_color(points, values, title):
    fig = plt.figure(figsize=(7,6))
    ax = fig.add_subplot(111, projection='3d')


    sc = ax.scatter(points[:,0], points[:,1], points[:,2],
                    c=values, cmap='RdYlGn_r', vmin=0, vmax=0.20, s=5)


    cbar = plt.colorbar(sc, ax=ax, shrink=0.7)
    cbar.set_label(title )

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    plt.tight_layout()
    plt.show()"""


# plot_3d_color(R, A_err, 'Angular distance with alpha=0,Degree=2')
