import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
data = np.load("workspace_samples_0_50_step_21.npy", allow_pickle=True).item()
R_NN = np.load("outputs/R_pred.npy")

F=data["forces"]
R=data["r_OP"]




poly = PolynomialFeatures(degree=2, include_bias=False)#Polynomial Feature mapping
F_poly = poly.fit_transform(F)


model = MultiOutputRegressor(Ridge(alpha=0))#so here I use simple linear Regression
model.fit(F_poly, R)
R_pred = model.predict(F_poly)#?




var_r_pred=np.var(R_pred)
#print("var_r_pred=",var_r_pred)
#R2=1-mse/var_r_pred
#print("R^2=",R2)#when R2≈1➡very good fitting'''
R_OP_diff = np.abs(R - R_pred)
#Maxerr=np.max(R_OP_diff,axis=0)
err=np.linalg.norm(R_NN- R_pred, axis=1)#use Eucl-dist to estimate diff
err2=np.linalg.norm(R- R_pred, axis=1)
err3=np.linalg.norm(R- R_NN, axis=1)
Maxdist = np.max(err)
Maxdist2=np.max(err2)
Maxdist3=np.max(err3)

print("R_NN&R_pred",Maxdist)
print("R&R_pred",Maxdist2)
print("R&R_NN",Maxdist3)





