import os, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd

# ================== SETUP ==================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIENTS = ["client_1", "client_2", "client_3"]
DATA_DIR = "processed_data_25_28"
OUT_DIR  = "outputs_25_28"
ATTN_DIR = os.path.join(OUT_DIR, "attention_weights")

LOCAL_EPOCHS = 5
BATCH_SIZE = 64
LR = 1e-4
MAX_ROUNDS = 50
PATIENCE = 5

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ATTN_DIR, exist_ok=True)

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
        self.samples = len(self.data["X_train"])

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
        patience = 0

        for r in range(1, MAX_ROUNDS + 1):
            models, weights = [], []
            total = sum(c.samples for c in self.clients)

            for c in self.clients:
                models.append(c.train(self.model))
                weights.append(c.samples / total)

            self.aggregate(models, weights)

            losses = []
            for cid in CLIENTS:
                data = np.load(f"{DATA_DIR}/{cid}_global_val.npz")
                X = torch.tensor(data["X"]).float().to(DEVICE)
                y = data["y"]

                with torch.no_grad():
                    preds = self.model(X).cpu().numpy()

                losses.append(mean_absolute_error(y, preds))

            gv = np.mean(losses)
            self.history.append({"round": r, "global_val_mae": gv})
            print(f"Round {r:02d} | Global Val MAE: {gv:.4f}")

            if gv < best:
                best = gv
                patience = 0
            else:
                patience += 1
                if patience >= PATIENCE:
                    break

        # A) per-round global validation loss
        pd.DataFrame(self.history).to_csv(
            os.path.join(OUT_DIR, "global_val_history.csv"),
            index=False
        )

        # D) save global model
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

        # B) local test metrics
        pd.DataFrame(local_rows).to_csv(
            os.path.join(OUT_DIR, "local_test_metrics.csv"),
            index=False
        )

        # C) global test metrics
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
    print("✅ Training complete. All outputs saved to /outputs")
