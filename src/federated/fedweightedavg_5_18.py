import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd

# ================== REPRODUCIBILITY ==================
torch.manual_seed(42)
np.random.seed(42)

# ================== SETUP ==================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = "processed_data"
OUT_DIR = "outputs"
ATTN_DIR = os.path.join(OUT_DIR, "attention_weights")

LOCAL_EPOCHS = 5
BATCH_SIZE = 64
LR = 1e-4
MAX_ROUNDS = 50
PATIENCE = 5
ALPHA = 5.0   # Softmax sensitivity

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ATTN_DIR, exist_ok=True)

# Automatically detect clients (batteries)
CLIENTS = sorted([
    f.split("_data.npz")[0]
    for f in os.listdir(DATA_DIR)
    if f.endswith("_data.npz")
])

print("Detected Clients:", CLIENTS)

# ================== MODEL ==================

class CNNLSTMAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(7, 64, 3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.attn = nn.Linear(64, 1)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, return_attn=False):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv(x))
        x = x.permute(0, 2, 1)

        out, _ = self.lstm(x)
        w = torch.softmax(self.attn(out), dim=1)
        context = torch.sum(w * out, dim=1)
        pred = self.fc(context).squeeze()

        if return_attn:
            return pred, w.squeeze(-1)
        return pred

# ================== CLIENT ==================

class Client:
    def __init__(self, cid):
        self.cid = cid
        self.data = np.load(f"{DATA_DIR}/{cid}_data.npz")

    def train(self, global_model):
        model = copy.deepcopy(global_model).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.L1Loss()

        X = torch.tensor(self.data["X_train"]).float().to(DEVICE)
        y = torch.tensor(self.data["y_train"]).float().to(DEVICE)

        model.train()
        for _ in range(LOCAL_EPOCHS):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                loss = loss_fn(model(X[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

        return model

# ================== FED TRAINER ==================

class FederatedTrainer:
    def __init__(self):
        self.model = CNNLSTMAttention().to(DEVICE)
        self.clients = [Client(c) for c in CLIENTS]
        self.history = []

    def aggregate(self, models, weights):
        new_state = copy.deepcopy(self.model.state_dict())
        for k in new_state:
            new_state[k] = sum(
                weights[i] * models[i].state_dict()[k]
                for i in range(len(models))
            )
        self.model.load_state_dict(new_state)

    def train(self):
        best = float("inf")
        patience_counter = 0

        for r in range(1, MAX_ROUNDS + 1):
            models = []
            rmse_values = []

            # ===== Local Training + Validation =====
            for c in self.clients:
                local_model = c.train(self.model)
                models.append(local_model)

                data = np.load(f"{DATA_DIR}/{c.cid}_global_val.npz")
                X_val = torch.tensor(data["X"]).float().to(DEVICE)
                y_val = data["y"]

                with torch.no_grad():
                    preds = local_model(X_val).cpu().numpy()

                rmse = np.sqrt(mean_squared_error(y_val, preds))
                rmse_values.append(rmse)

            # ===== Softmax RMSE Weighting =====
            exp_weights = [np.exp(-ALPHA * l) for l in rmse_values]
            total_exp = sum(exp_weights)
            weights = [w / total_exp for w in exp_weights]

            self.aggregate(models, weights)

            # ===== Global Validation =====
            global_losses = []
            for cid in CLIENTS:
                data = np.load(f"{DATA_DIR}/{cid}_global_val.npz")
                X = torch.tensor(data["X"]).float().to(DEVICE)
                y = data["y"]

                with torch.no_grad():
                    preds = self.model(X).cpu().numpy()

                global_losses.append(
                    np.sqrt(mean_squared_error(y, preds))
                )

            gv = np.mean(global_losses)
            self.history.append({"round": r, "global_val_rmse": gv})
            print(f"Round {r:02d} | Global Val RMSE: {gv:.4f}")

            if gv < best:
                best = gv
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    break

        pd.DataFrame(self.history).to_csv(
            os.path.join(OUT_DIR, "global_val_history.csv"),
            index=False
        )

        torch.save(
            self.model.state_dict(),
            os.path.join(OUT_DIR, "global_model.pt")
        )

        self.final_evaluation()

    # ================== FINAL EVALUATION ==================

    def final_evaluation(self):
        local_rows = []
        global_preds, global_targets = [], []

        self.model.eval()

        for cid in CLIENTS:
            data = np.load(f"{DATA_DIR}/{cid}_global_test.npz")
            X = torch.tensor(data["X"]).float().to(DEVICE)
            y = data["y"]

            with torch.no_grad():
                preds, attn = self.model(X, return_attn=True)

            preds = preds.cpu().numpy()
            attn = attn.cpu().numpy()

            mae = mean_absolute_error(y, preds)
            rmse = np.sqrt(mean_squared_error(y, preds))

            local_rows.append({
                "client": cid,
                "MAE": mae,
                "RMSE": rmse
            })

            np.save(
                os.path.join(ATTN_DIR, f"{cid}_attention.npy"),
                attn
            )

            global_preds.append(preds)
            global_targets.append(y)

        pd.DataFrame(local_rows).to_csv(
            os.path.join(OUT_DIR, "local_test_metrics.csv"),
            index=False
        )

        gp = np.concatenate(global_preds)
        gt = np.concatenate(global_targets)

        g_mae = mean_absolute_error(gt, gp)
        g_rmse = np.sqrt(mean_squared_error(gt, gp))

        with open(os.path.join(OUT_DIR, "global_test_metrics.txt"), "w") as f:
            f.write(f"Global Test MAE: {g_mae:.4f}\n")
            f.write(f"Global Test RMSE: {g_rmse:.4f}\n")

# ================== RUN ==================

if __name__ == "__main__":
    FederatedTrainer().train()
    print("Training complete. Outputs saved.")
