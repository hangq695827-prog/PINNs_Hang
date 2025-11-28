import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()

# print(data.keys())
# print(data["r_OP"].shape)
# print(data["forces"].shape)
F = data["forces"]
R = data["r_OP"]
LAM = data["r_OP_la"]
A_IB = data["A_IB"]
# print("forces.shape=",F.shape)
# print("r_op.shape=",R.shape)
# print(LAM.shape)
# print(A_IB.shape)
# F_train, _, R_train, _ 42)
# print("F_train_.shape=",F_train.shape, ";R_train.shape=",R= train_test_split(F, R, test_size=0.2, random_state=_train.shape)
"""#print original R_op ,can activate when needed
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(R[:, 0], R[:, 1], R[:, 2], s=1, alpha=0.5)  # s 控制点大小，alpha 控制透明度

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("3D Scatter of R")

plt.show()"""
R_preds = {}
errs = {}
for D in [
    2,
    3,
    4,
    5,
    6,
    7,
    8,
]:
    poly = PolynomialFeatures(
        degree=D, include_bias=False
    )  # Polynomial Feature mapping
    F_poly = poly.fit_transform(F)

    for alpha in [0]:
        model = MultiOutputRegressor(
            Ridge(alpha=alpha)
        )  # so here I use simple linear Regression
        model.fit(F_poly, R)
        R_pred = model.predict(F_poly)  # ?
        # print("predicted result shape", R_pred.shape)
        # try to get coef_&intercept of ridge regression
        """for i, est in enumerate(model.estimators_):
            print("———————————————————————————————————————————————————————————————————————————————————————————————————————————")
            print(f"coef of No.{i+1}:")
            print(est.coef_)
            print("intercept:", est.intercept_)
            print("———————————————————————————————————————————————————————————————————————————————————————————————————————————")
"""
        # use MSE to calculate differences between real Value and Predicted Value(NG!!!!)
        # R_flat = R.flatten()
        # R_pred_flat = R_pred.flatten()
        # print("R_sub_flat.shape=",R_flat.shape, ";R_pred_flat.shape=",R_pred_flat.shape)
        # mse = mean_squared_error(R_flat, R_pred_flat)
        # print("MSE:", mse)#use MSE to calculate differences between real Value and Predicted Value

        var_r_pred = np.var(R_pred)
        # print("var_r_pred=",var_r_pred)
        # R2=1-mse/var_r_pred
        # print("R^2=",R2)#when R2≈1➡very good fitting'''
        R_OP_diff = np.abs(R - R_pred)
        # Maxerr=np.max(R_OP_diff,axis=0)
        err = np.linalg.norm(R - R_pred, axis=1)  # use Eucl-dist to estimate diff
        Maxdist = np.max(err)
        print(",Maxdist=", Maxdist, "D=", D, "alpha=", alpha)
        R_preds[D] = R_pred
        errs[D] = err


R_pred2 = R_preds[2]
R_pred3 = R_preds[3]
R_pred4 = R_preds[4]
err2 = errs[2]
err3 = errs[3]
err4 = errs[4]


# PLOT
vmin = min(err2.min(), err3.min(), err4.min())
vmax = max(err2.max(), err3.max(), err4.max())
# For plot together
"""fig, axs = plt.subplots(1, 3, subplot_kw={'projection':'3d'}, figsize=(18,6))
for ax in axs:
    ax.tick_params(labelsize=6)
    ax.set_xlabel("R1", fontsize=6)
    ax.set_ylabel("R2", fontsize=6)
    ax.set_zlabel("R3", fontsize=6)

# Degree=2
sc1 = axs[0].scatter(R[:,0], R[:,1], R[:,2],
                     c=err2, cmap="RdYlGn_r", vmin=vmin, vmax=vmax, s=2, marker='^')
axs[0].set_title("R_pred vs R (Degree=2)")
axs[0].set_xlabel("R1(X)"); axs[0].set_ylabel("R2(Y)"); axs[0].set_zlabel("R3(Z)")

# Degree=3
sc2 = axs[1].scatter(R[:,0], R[:,1], R[:,2],
                     c=err3, cmap="RdYlGn_r", vmin=vmin, vmax=vmax, s=2, marker='^')
axs[1].set_title("R_pred vs R (Degree=3)")
axs[1].set_xlabel("R1(X)"); axs[1].set_ylabel("R2(Y)"); axs[1].set_zlabel("R3(Z)")

# Degree=4
sc3 = axs[2].scatter(R[:,0], R[:,1], R[:,2],
                     c=err4, cmap="RdYlGn_r", vmin=vmin, vmax=vmax, s=2, marker='^')
axs[2].set_title("R_pred vs R (Degree=4)")
axs[2].set_xlabel("R1(X)"); axs[2].set_ylabel("R2(Y)"); axs[2].set_zlabel("R3(Z)")

shrink = 0.86
#  colorbar
cax = fig.add_axes([0.2, 0.07, 0.6, 0.03])
cbar = fig.colorbar(sc1, cax=cax, orientation='horizontal')
cbar.set_label("Errors(Euclidean distance between R&R_pred")"""


"""plt.tight_layout()
plt.show()"""


# For plot seperately
def plot_R_error(R, errors, degree, vmin, vmax):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        R[:, 0], R[:, 1], R[:, 2], c=errors, cmap="RdYlGn_r", vmin=vmin, vmax=vmax, s=2
    )

    ax.set_title(f"Displacement error distributions with polynomial degree = {degree}")
    ax.set_xlabel("R1 (X)/mm")
    ax.set_ylabel("R2 (Y)/mm")
    ax.set_zlabel("R3 (Z)/mm")

    # colorbar
    cbar = fig.colorbar(sc, orientation="horizontal", shrink=0.8, pad=0.15)
    cbar.set_label("Displacement errors/mm")

    plt.tight_layout()
    plt.show()


# PLOT
"""plot_R_error(R, err2, 2, vmin, vmax)
plot_R_error(R, err3, 3, vmin, vmax)
plot_R_error(R, err4, 4, vmin, vmax)"""
