import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline

data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()

# print(data.keys())
# print(data["r_OP"].shape)
# print(data["forces"].shape)
F = data["forces"]
R = data["r_OP"]
LAM = data["r_OP_la"]
A_IB = data["A_IB"]
print(LAM.shape)


"""LAM_preds = {}
errs={}"""

for i in [0, 1, 2, 3]:
    F_train, F_test, LAM_train, LAM_test = train_test_split(F, LAM, test_size=0.6)
    print("DID", i + 1)
    for D in [3]:
        poly = PolynomialFeatures(
            degree=D, include_bias=False
        )  # Polynomial Feature mapping
        F_poly = poly.fit_transform(F_train)
        LAM_re = LAM_train.reshape(LAM_train.shape[0], -1)
        print(LAM_re.shape)
        # print(LAM[0])
        # print(LAM_re[0])
        # print(LAM_re[0].reshape(3, 4))
        # print("F_poly.shape=",F_poly.shape)
        for alpha in [
            0.1,
            1,
            10,
        ]:  # (using this line code we can know α has no visible effect on max error)!!!!!!
            model = make_pipeline(
                PolynomialFeatures(degree=D, include_bias=False),
                StandardScaler(with_mean=False),
                Ridge(alpha=alpha, fit_intercept=True),
            )
            model.fit(F_poly, LAM_re)
            LAM_re_pred = model.predict(F_poly)  # (N, 12)
            LAM_pred = LAM_re_pred.reshape(-1, 3, 4)  # (N, 3, 4)
            # print(LAM_re_pred[0])
            # print(LAM_pred[0])

            # Polynomial Feature mapping + Liner regression=Polynomial regression?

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

            # var_r_pred=np.var(R_pred)
            # print("var_r_pred=",var_r_pred)
            # R2=1-mse/var_r_pred
            # print("R^2=",R2)#when R2≈1➡very good fitting'''
            # R_OP_diff = np.abs(R - R_pred)
            # Maxerr=np.max(R_OP_diff,axis=0)
            err = np.linalg.norm(
                LAM_train - LAM_pred, axis=1
            )  # use Eucl-dist to estimate diff
            Maxdist = np.max(err)
            print(",Maxdist=", Maxdist, "D=", D, "alpha=", alpha)
            """LAM_preds[D] = LAM_pred
            errs[D] = err"""

    """LAM_pred2 = LAM_preds[2]
    LAM_pred3 = LAM_preds[3]
    LAM_pred4 = LAM_preds[4]
    err2 = errs[2]
    err3 = errs[3]
    err4 = errs[4]
    print(LAM_pred2.shape)"""
