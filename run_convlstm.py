"""
Train and evaluate ConvLSTM for spatiotemporal prediction.
Task: Given T1-T4 indicators → Predict T5 indicators.
Compare with linear extrapolation baseline.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
import sys
sys.path.insert(0, '/root/autodl-tmp/desertification')
from src.models.convlstm import ConvLSTMPredictor

PATCHES_DIR = Path("/root/autodl-tmp/patches")
RESULTS = Path("/root/autodl-tmp/desertification/results")

NORM = {
    "ndvi":   {"p1": 0.14176, "p99": 0.76624},
    "albedo": {"p1": 0.12414, "p99": 0.33330},
    "lst":    {"p1": 9.74952, "p99": 25.11080},
    "tgsi":   {"p1": 0.16734, "p99": 0.29967},
}

def denorm(d, ind):
    return d * (NORM[ind]['p99'] - NORM[ind]['p1']) + NORM[ind]['p1']


class PredictionDataset(Dataset):
    """Input: T1-T4, Target: T5 (all 4 indicators)."""
    def __init__(self, data):
        self.data = data  # (N, 5, 4, 64, 64)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx, :4].astype(np.float32)  # (4, 4, 64, 64)
        y = self.data[idx, 4].astype(np.float32)    # (4, 64, 64)
        return torch.from_numpy(x), torch.from_numpy(y)


def linear_extrapolation(data):
    """Baseline: linear extrapolation from T1-T4 to predict T5."""
    # Fit linear trend per pixel per indicator
    N = len(data)
    predictions = np.zeros((N, 4, 64, 64), dtype=np.float32)

    t = np.arange(4, dtype=np.float32)  # [0, 1, 2, 3]
    t_mean = t.mean()
    t_var = ((t - t_mean) ** 2).sum()

    for i in range(N):
        for c in range(4):
            y = data[i, :4, c]  # (4, 64, 64)
            y_mean = y.mean(axis=0)
            # slope = sum((t-t_mean)*(y-y_mean)) / sum((t-t_mean)^2)
            slope = sum((t[j] - t_mean) * (y[j] - y_mean) for j in range(4)) / t_var
            intercept = y_mean - slope * t_mean
            predictions[i, c] = slope * 4 + intercept  # t=4 for T5

    return np.clip(predictions, 0, 1)


def persistence_baseline(data):
    """Baseline: just use T4 as prediction for T5."""
    return data[:, 3].copy()  # (N, 4, 64, 64)


def evaluate_predictions(predictions, targets, indicator_names=['ndvi', 'albedo', 'lst', 'tgsi']):
    """Compute per-indicator metrics."""
    results = {}
    for c, ind in enumerate(indicator_names):
        pred = predictions[:, c].ravel()
        true = targets[:, c].ravel()

        # Metrics on normalized values
        mae = np.abs(pred - true).mean()
        rmse = np.sqrt(((pred - true) ** 2).mean())
        ss_res = ((pred - true) ** 2).sum()
        ss_tot = ((true - true.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        # Also compute in physical units
        pred_phys = denorm(pred, ind)
        true_phys = denorm(true, ind)
        mae_phys = np.abs(pred_phys - true_phys).mean()
        rmse_phys = np.sqrt(((pred_phys - true_phys) ** 2).mean())

        results[ind] = {
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2),
            'mae_physical': float(mae_phys),
            'rmse_physical': float(rmse_phys),
        }

    # Overall
    pred_all = predictions.ravel()
    true_all = targets.ravel()
    results['overall'] = {
        'mae': float(np.abs(pred_all - true_all).mean()),
        'rmse': float(np.sqrt(((pred_all - true_all) ** 2).mean())),
        'r2': float(1 - ((pred_all - true_all) ** 2).sum() / ((true_all - true_all.mean()) ** 2).sum()),
    }
    return results


def train_convlstm():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data
    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    val_data = np.load(PATCHES_DIR / "val_data.npy", mmap_mode='r')
    test_data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')

    print(f"Train: {train_data.shape}, Val: {val_data.shape}, Test: {test_data.shape}")

    train_ds = PredictionDataset(train_data)
    val_ds = PredictionDataset(val_data)
    test_ds = PredictionDataset(test_data)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    model = ConvLSTMPredictor(in_channels=4, hidden_channels=96, num_layers=2, out_channels=4).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    # Combined loss: MSE + L1 for better convergence
    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()
    criterion = lambda pred, target: mse_loss(pred, target) + 0.1 * l1_loss(pred, target)

    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0

    for epoch in range(80):
        # Train
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_ds)

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += criterion(pred, y).item() * x.size(0)
        val_loss /= len(val_ds)

        scheduler.step()

        if epoch % 5 == 0 or epoch == 49:
            print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), RESULTS / "models" / "convlstm_best.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"Best val loss: {best_val_loss:.6f}")

    # ============ Evaluate ============
    model.load_state_dict(torch.load(RESULTS / "models" / "convlstm_best.pth", weights_only=True))
    model.eval()

    # Get test predictions
    test_preds = []
    test_targets = []
    with torch.no_grad():
        for i in range(0, len(test_data), 32):
            batch = test_data[i:i+32, :4].astype(np.float32)
            x = torch.from_numpy(batch).to(device)
            pred = model(x).cpu().numpy()
            test_preds.append(pred)
            test_targets.append(test_data[i:i+32, 4].astype(np.float32))

    test_preds = np.concatenate(test_preds, axis=0)
    test_targets = np.concatenate(test_targets, axis=0)
    test_preds = np.clip(test_preds, 0, 1)

    print("\n===== ConvLSTM Results =====")
    convlstm_results = evaluate_predictions(test_preds, test_targets)
    for ind, metrics in convlstm_results.items():
        if ind == 'overall':
            print(f"  Overall: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")
        else:
            print(f"  {ind.upper():>6s}: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")

    # ============ Baselines ============
    print("\n===== Linear Extrapolation =====")
    linear_preds = linear_extrapolation(test_data[:])
    linear_results = evaluate_predictions(linear_preds, test_targets)
    for ind, metrics in linear_results.items():
        if ind == 'overall':
            print(f"  Overall: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")
        else:
            print(f"  {ind.upper():>6s}: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")

    print("\n===== Persistence (T4→T5) =====")
    persist_preds = persistence_baseline(test_data[:])
    persist_results = evaluate_predictions(persist_preds, test_targets)
    for ind, metrics in persist_results.items():
        if ind == 'overall':
            print(f"  Overall: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")
        else:
            print(f"  {ind.upper():>6s}: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")

    # Save results
    all_results = {
        'convlstm': convlstm_results,
        'linear_extrapolation': linear_results,
        'persistence': persist_results,
    }
    with open(RESULTS / "tables" / "prediction_results.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: prediction_results.json")

    # Save some sample predictions for visualization
    np.save(RESULTS / "convlstm_test_preds.npy", test_preds[:100])
    np.save(RESULTS / "convlstm_test_targets.npy", test_targets[:100])
    np.save(RESULTS / "linear_test_preds.npy", linear_preds[:100])
    print("Saved prediction samples for visualization")


if __name__ == "__main__":
    train_convlstm()
