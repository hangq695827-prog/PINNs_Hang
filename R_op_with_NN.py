# -*- coding: utf-8 -*-
"""
R <- F 回归（sklearn PolynomialFeatures，按 batch 动态 transform；Windows 友好）
"""

import os
import numpy as np
from typing import Tuple
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import PolynomialFeatures
from functools import partial

# ======================
# setting here
# ======================
DATA_PATH = "./"
DICT_NPY = "workspace_samples_0_50_step_21.npy"
F_KEY = "forces"
R_KEY = "r_OP"

OUT_DIR = "./outputs"

SEED = 42
BATCH_SIZE = 4096
LR = 1e-3
MAX_EPOCHS = 100
PATIENCE = 10
WEIGHT_DECAY = 0.0
VAL_SPLIT = 0.1

POLY_DEGREE = 2
INCLUDE_BIAS = False
INTERACTION_ONLY = False

USE_HIDDEN = True

# environment setting for windows
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")#choose GPU or CPU
IS_CUDA = (device.type == "cuda")


NUM_WORKERS = 0
PIN_MEMORY = IS_CUDA
USE_AMP = IS_CUDA

# ======================
# load data
# ======================
def load_FR_from_npydict(path: str, fkey: str = "forces", rkey: str = "r_OP") -> Tuple[np.ndarray, np.ndarray]:
    obj = np.load(path, allow_pickle=True)
    data = obj.item() if hasattr(obj, "item") else obj
    F = np.asarray(data[fkey], dtype=np.float32)
    R = np.asarray(data[rkey], dtype=np.float32)

    return F, R

# ======================
# data set
# ======================
class BigRegressionDataset(Dataset):#from"torch.utils.data.Dataset"
    def __init__(self, F_np: np.ndarray, R_np: np.ndarray, normalize: bool = True):
        assert F_np.shape[0] == R_np.shape[0]
        assert F_np.shape[1] == 4 and R_np.shape[1] == 3#for checking shape
        self.F = F_np.astype(np.float32)
        self.R = R_np.astype(np.float32)#turn it into float32
        self.normalize = normalize#normalize(?) can set at the beginning
        self.F_mean = self.F.mean(axis=0, keepdims=True)
        self.F_std  = self.F.std(axis=0,  keepdims=True) + 1e-12
        self.R_mean = self.R.mean(axis=0, keepdims=True)
        self.R_std  = self.R.std(axis=0,  keepdims=True) + 1e-12#calculat std and mean use 1e-12 to avoid dividing by 0

    def __len__(self):
        return self.F.shape[0]

    def _normF(self, x):
        return (x - self.F_mean) / self.F_std if self.normalize else x#normalize F or not

    def __getitem__(self, idx):
        F = torch.from_numpy(self._normF(self.F[idx:idx+1])).squeeze(0)  # (4,)
        R = torch.from_numpy((self.R[idx:idx+1] - self.R_mean) / self.R_std).squeeze(0) \
            if self.normalize else torch.from_numpy(self.R[idx:idx+1]).squeeze(0)
        return F, R

# ======================
# use following settings for execution windows friendly(but I dont know how)
# ======================
def collate_poly(batch, degree: int, poly: PolynomialFeatures, device: torch.device):

    F_list, R_list = zip(*batch)
    F_t = torch.stack(F_list)                # (B,4) 标准化后的 F（CPU）
    R   = torch.stack(R_list).to(device)     # (B,3) 标准化空间

    if degree == 1:
        X = F_t.to(device)
    else:
        # sklearn 接收 numpy；仅对当前 batch 做 transform
        X_np = poly.transform(F_t.numpy())   # (B, Dpoly)
        X = torch.from_numpy(X_np).to(device, dtype=R.dtype)
    return X, R

def collate_poly_raw(batch, degree: int, poly: PolynomialFeatures, device: torch.device):

    F_list, R_list = zip(*batch)
    F_t = torch.stack(F_list)                # (B,4) 标准化后的 F（CPU）
    R   = torch.stack(R_list).to(device)     # (B,3) 标准化后的 R
    if degree == 1:
        X = F_t.to(device)
    else:
        X_np = poly.transform(F_t.numpy())
        X = torch.from_numpy(X_np).to(device, dtype=R.dtype)
    return X, F_t, R

# ======================
# model
# ======================
class LinearHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 3):#no activation in () means Identity(?)
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim, bias=True)
    def forward(self, x):#mono direction
        return self.fc(x)

class OneHiddenMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 3, activation: str = "tanh"):
        super().__init__()
        act = {"relu": nn.ReLU(), "gelu": nn.GELU(), "tanh": nn.Tanh(), "identity": nn.Identity()}[activation]
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), act, nn.Linear(hidden, out_dim))#direction linear→acti→lin with outdim=3
    def forward(self, x):
        return self.net(x)

# ======================
# training
# ======================
def train_model(dataset: BigRegressionDataset, poly: PolynomialFeatures, degree: int, use_hidden: bool = True) -> nn.Module:
    in_dim = 4 if degree == 1 else int(poly.n_output_features_)
    model = (OneHiddenMLP(in_dim, hidden=128, out_dim=3, activation="tanh")
             if use_hidden else LinearHead(in_dim, out_dim=3)).to(device)
    #————————————————————————————————————————————————————————————————————
    #split training set and test set
    n_total = len(dataset)
    n_val   = int(n_total * VAL_SPLIT)
    n_train = n_total - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(SEED))

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        collate_fn=partial(collate_poly, degree=degree, poly=poly, device=device)
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        collate_fn=partial(collate_poly, degree=degree, poly=poly, device=device)
    )
    #————————————————————————————————————————————————————————————————————————————-
    #  torch.amp
    from torch.amp import GradScaler, autocast
    scaler = GradScaler(enabled=USE_AMP)
    optim  = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()#choose loss function!!!!here may need to be discussed

    best_val = float("inf")
    best_state = None
    patience = PATIENCE

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()#
        train_loss = 0.0#ini
        for X, R in train_loader:
            optim.zero_grad(set_to_none=True)#hardware
            with autocast(device_type="cuda", enabled=USE_AMP):#+1
                pred = model(X)#put batch into model get R_pred_batch with shape(batch size，3）
                loss = loss_fn(pred, R)#loss ,here MSE,could change
            scaler.scale(loss).backward()#+1
            scaler.step(optim)#+1
            scaler.update()#+1
            train_loss += loss.item() * X.size(0)
        train_loss /= n_train#cal aver loss :train_loss=batch_loss×batch_size，so here we div n_train

        # validation
        model.eval()
        val_loss = 0.0#ini loss again
        with torch.no_grad():#stop grad cal ;only vali,no cal again
            for X, R in val_loader:
                pred = model(X)
                val_loss += loss_fn(pred, R).item() * X.size(0)#use same loss with training
        val_loss /= n_val#again aver loss

        print(f"Epoch {epoch:03d} | train MSE={train_loss:.6f} | val MSE={val_loss:.6f}")

        # early stopping
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

# ======================
# estimate and data output:to cal MSE&MAE and output data(?)
# ======================
@torch.no_grad()
def evaluate_and_export(model: nn.Module, dataset: BigRegressionDataset, poly: PolynomialFeatures, degree: int):
    os.makedirs(OUT_DIR, exist_ok=True)
    model.eval()

    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        collate_fn=partial(collate_poly_raw, degree=degree, poly=poly, device=device)
    )

    n = len(dataset)
    preds = np.empty((n, 3), dtype=np.float32)#for saving R_pred
    gts   = np.empty((n, 3), dtype=np.float32)#for saving R
    cursor = 0

    R_mean = dataset.R_mean.astype(np.float32)
    R_std  = dataset.R_std.astype(np.float32)

    for X, F_norm, R_norm in loader:
        Y_norm = model(X)
        Y = Y_norm * torch.from_numpy(R_std).to(Y_norm.device) + torch.from_numpy(R_mean).to(Y_norm.device)
        R_true = R_norm * torch.from_numpy(R_std).to(R_norm.device) + torch.from_numpy(R_mean).to(R_norm.device)

        bsz = Y.shape[0]
        preds[cursor:cursor+bsz] = Y.cpu().numpy()
        gts[cursor:cursor+bsz]   = R_true.cpu().numpy()
        cursor += bsz

    mse = np.mean((preds - gts) ** 2)
    mae = np.mean(np.abs(preds - gts))
    print(f"Full-data MSE: {mse:.6f} | MAE: {mae:.6f}")

    np.save(os.path.join(OUT_DIR, "R_pred.npy"), preds)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "model.pt"))
    print(f"Saved -> {os.path.join(OUT_DIR,'R_pred.npy')} , {os.path.join(OUT_DIR,'model.pt')}")

# ======================
# main process
# ======================
def main():
    dict_npy_path = os.path.join(DATA_PATH, DICT_NPY)#z.B.data path=./,dict npy=workspace....npy
    F, R = load_FR_from_npydict(dict_npy_path, fkey=F_KEY, rkey=R_KEY)
    print(f"Loaded F: {F.shape}, R: {R.shape}")

    dataset = BigRegressionDataset(F, R, normalize=True)#z.B.:F_norm=(F-F_mean)/F_std but still dont know why we need norm

    poly = PolynomialFeatures(
        degree=POLY_DEGREE,
        include_bias=INCLUDE_BIAS,
        interaction_only=INTERACTION_ONLY
    )
    # poly feature mapping
    poly.fit(np.zeros((1, 4), dtype=np.float32))#[0,0,0,0] only for clearify input_dim

    if POLY_DEGREE == 1:
        print("Using degree=1 (no polynomial expansion).")
    else:
        print(f"Using PolynomialFeatures: degree={POLY_DEGREE}, "
              f"include_bias={INCLUDE_BIAS}, interaction_only={INTERACTION_ONLY}, "
              f"out_dim={poly.n_output_features_}")

    model = train_model(dataset, poly=poly, degree=POLY_DEGREE, use_hidden=USE_HIDDEN)
    evaluate_and_export(model, dataset, poly=poly, degree=POLY_DEGREE)

if __name__ == "__main__":#standard main process code form
    os.makedirs(OUT_DIR, exist_ok=True)
    main()
