import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from scipy.linalg import logm
from matplotlib.colors import LinearSegmentedColormap
data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()

#print(data.keys())
F=data["forces"]
R=data["r_OP"]
LAM=data["r_OP_la"]
A_IB=data["A_IB"]

'''print(A_IB.shape)
print(A_IB[10])
A0_T=A_IB[0].T
M=A0_T @ A_IB[100]
print(M)
logM = logm(M)
print(logM)'''

#start to use di




for Degree in [2,3,4]:
    poly = PolynomialFeatures(degree=Degree, include_bias=False)#Polynomial Feature mapping
    F_poly = poly.fit_transform(F)
    A_IB_re = A_IB.reshape(A_IB.shape[0], -1)
    omega_pre = logm(A_IB) # in n x 3 -> r_OP
    '''print(A_IB_re.shape)
    print(A_IB[0])
    print(A_IB_re[0])
    print(A_IB_re[0].reshape(3, 3))'''
    #print("F_poly.shape=",F_poly.shape)
    for alpha in [0]:#(using this line code we can know α has no visible effect on max error)!!!!!!
        model = MultiOutputRegressor(Ridge(alpha=alpha))#so here I use simple linear Regression
        model.fit(F_poly, A_IB_re)
        #Polynomial Feature mapping + Liner regression=Polynomial regression?

        A_IB_re_pred = model.predict(F_poly)
        A_IB_pred = A_IB_re_pred.reshape(-1, 3, 3)
        #print(A_IB_re_pred[0])
        #print(A_IB_pred[0])
        #print("predicted result shape", R_pred.shape)
        #try to get coef_&intercept of ridge regression
        model = MultiOutputRegressor(Ridge(alpha=alpha))  # so here I use simple linear Regression
        model.fit(F_poly, R)
        R_pred = model.predict(F_poly)





        def vee(skew):
            return np.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], axis=-1)


        def so3_log_vee(C, eps=1e-12):
            """
            Input: C (...,3,3)
            Output: w (...,3) = vee(log C)
            """
            skew = C - np.swapaxes(C, -1, -2)#𝐶-𝐶⊤
            s = vee(skew)  # (...,3)
            sin_th = 0.5 * np.linalg.norm(s, axis=-1)  # |sinθ|=||s||/2
            cos_th = (np.trace(C, axis1=-2, axis2=-1) - 1.0) * 0.5
            th = np.arctan2(sin_th, np.clip(cos_th, -1.0, 1.0))  # θ∈[0,π]
            denom = 2.0 * np.maximum(sin_th, eps)#if sinθ=0，use small value replace it
            factor = th / denom#∨(logC)=（θ/2sinθ）s
            small = sin_th < 1e-6
            if np.any(small):
                factor = factor.copy()
                factor[small] = 0.5  # θ/(2 sinθ)->1/2 if θ→0
            return factor[..., None] * s


        # --- MAIN PROCESS ---
        def compute_metrics(R, R_pred, A_IB, A_IB_pred):

            # 1)  R
            R_err = np.linalg.norm(R - R_pred, axis=1)  # (N,)

            # 2)  A
            C_rel = np.einsum('...ji,...jk->...ik', A_IB, A_IB_pred)  # A_IB^T @ A_IB_pred
            w = so3_log_vee(C_rel)  # (N,3)
            A_err = np.linalg.norm(w, axis=1)  # (N,)

            # 3) D = R + A
            D = R_err + A_err

            # 4)
            R_min, R_max = np.min(R_err), np.max(R_err)
            A_min, A_max = np.min(A_err), np.max(A_err)
            rng_R = np.abs(R_max - R_min)
            rng_A = np.abs(A_max - A_min)
            #print("————————————————————————————————————————")
            #print("Rmin,Rmax,Amin,Amax,RNG_R,A=",R_min,R_max,A_min,A_max,rng_R,rng_A)



            #5
            r = np.abs(R_err-R_min) / rng_R
            a = np.abs(A_err-A_min) / rng_A
            e = (r + a)/2

            stats = dict(R_min=R_min, R_max=R_max, A_min=A_min, A_max=A_max,
                         rng_R=rng_R, rng_A=rng_A)

            return R_err, A_err, D, r, a, e, stats


        R_err, A_err, D, r, a, e, stats = compute_metrics(R, R_pred, A_IB, A_IB_pred)
        #print("R_err", R_err.shape)
        #print("A_err", A_err.shape)
        #print("e shape", e.shape)
        #print("e",e)
        Maxerr = np.max(e)
        #print("rmax,amax=",np.max(r),np.max(a))
        #print(",MaxAngularDist=", np.max(A_err), "Degree=", Degree, "alpha=", alpha)
vmin=np.min(A_err)
vmax=np.max(A_err)

colors = ["green", "yellow", "red"]
cmap = LinearSegmentedColormap.from_list("gyr", colors, N=256)
def plot_3d_color(points, values, title):
    fig = plt.figure(figsize=(7,6))
    ax = fig.add_subplot(111, projection='3d')


    sc = ax.scatter(points[:,0], points[:,1], points[:,2],
                    c=values, cmap='RdYlGn_r', vmin=0, vmax=0.25, s=5)


    cbar = plt.colorbar(sc, ax=ax, shrink=0.7)
    cbar.set_label(title )

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    plt.tight_layout()
    plt.show()

# === 分别绘制 r, a, e 三个 ===
plot_3d_color(R, A_err, 'Angular distance with alpha=0,Degree=4')














