"""
Multi-step prediction experiment.
- 1-step: T1-T4 → T5
- 2-step: T1-T3 → T5 (autoregressive: predict T4 first, then T5)
- 3-step: T1-T2 → T5 (predict T3, T4, T5 sequentially)
Compare ConvLSTM vs persistence vs linear extrapolation.
"""
import numpy as np
import torch
import json
from pathlib import Path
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

def evaluate(preds, targets):
    results = {}
    indicators = ['ndvi', 'albedo', 'lst', 'tgsi']
    for c, ind in enumerate(indicators):
        p = preds[:, c].ravel()
        t = targets[:, c].ravel()
        mae = float(np.abs(p - t).mean())
        rmse = float(np.sqrt(((p - t) ** 2).mean()))
        ss_res = ((p - t) ** 2).sum()
        ss_tot = ((t - t.mean()) ** 2).sum()
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0
        results[ind] = {'mae': mae, 'rmse': rmse, 'r2': r2}

    p_all = preds.ravel()
    t_all = targets.ravel()
    results['overall'] = {
        'mae': float(np.abs(p_all - t_all).mean()),
        'rmse': float(np.sqrt(((p_all - t_all) ** 2).mean())),
        'r2': float(1 - ((p_all - t_all) ** 2).sum() / ((t_all - t_all.mean()) ** 2).sum()),
    }
    return results


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_data = np.load(PATCHES_DIR / "test_data.npy")  # (N, 5, 4, 64, 64)
    N = len(test_data)
    print(f"Test patches: {N}")

    # Load ConvLSTM (trained for 4→1 step prediction)
    model = ConvLSTMPredictor(in_channels=4, hidden_channels=96, num_layers=2, out_channels=4).to(device)
    model.load_state_dict(torch.load(RESULTS / "models" / "convlstm_best.pth",
                                      weights_only=True, map_location=device))
    model.eval()

    targets = test_data[:, 4]  # T5 ground truth

    all_results = {}

    # ===== 1-step: T1-T4 → T5 =====
    print("\n===== 1-step: T1-T4 → T5 =====")
    preds_1step = []
    with torch.no_grad():
        for i in range(0, N, 32):
            x = torch.from_numpy(test_data[i:i+32, :4].astype(np.float32)).to(device)
            p = model(x).cpu().numpy()
            preds_1step.append(p)
    preds_1step = np.clip(np.concatenate(preds_1step), 0, 1)
    r1 = evaluate(preds_1step, targets)
    print(f"  Overall R²={r1['overall']['r2']:.4f}, MAE={r1['overall']['mae']:.4f}")
    all_results['1_step'] = r1

    # ===== 2-step: T1-T3 → T4 → T5 =====
    print("\n===== 2-step: T1-T3 → T4 → T5 =====")
    preds_2step = []
    with torch.no_grad():
        for i in range(0, N, 32):
            batch = test_data[i:i+32].astype(np.float32)
            # Step 1: predict T4 from T1-T3 (pad with zeros to make 4 timesteps)
            # Use T1,T2,T3 + zeros as 4-step input
            x_3 = np.zeros((len(batch), 4, 4, 64, 64), dtype=np.float32)
            x_3[:, :3] = batch[:, :3]
            x_3[:, 3] = batch[:, 2]  # repeat T3 as padding
            x_t = torch.from_numpy(x_3).to(device)
            pred_t4 = model(x_t).cpu().numpy()
            pred_t4 = np.clip(pred_t4, 0, 1)

            # Step 2: predict T5 from T2,T3,pred_T4 (+ T3 padding)
            x_4 = np.zeros((len(batch), 4, 4, 64, 64), dtype=np.float32)
            x_4[:, 0] = batch[:, 1]  # T2
            x_4[:, 1] = batch[:, 2]  # T3
            x_4[:, 2] = pred_t4      # predicted T4
            x_4[:, 3] = pred_t4      # padding
            x_t2 = torch.from_numpy(x_4).to(device)
            pred_t5 = model(x_t2).cpu().numpy()
            preds_2step.append(np.clip(pred_t5, 0, 1))

    preds_2step = np.concatenate(preds_2step)
    r2 = evaluate(preds_2step, targets)
    print(f"  Overall R²={r2['overall']['r2']:.4f}, MAE={r2['overall']['mae']:.4f}")
    all_results['2_step'] = r2

    # ===== 3-step: T1-T2 → T3 → T4 → T5 =====
    print("\n===== 3-step: T1-T2 → T3 → T4 → T5 =====")
    preds_3step = []
    with torch.no_grad():
        for i in range(0, N, 32):
            batch = test_data[i:i+32].astype(np.float32)

            # Step 1: T1,T2,T2,T2 → predict T3
            x = np.zeros((len(batch), 4, 4, 64, 64), dtype=np.float32)
            x[:, 0] = batch[:, 0]
            x[:, 1] = batch[:, 1]
            x[:, 2] = batch[:, 1]  # padding
            x[:, 3] = batch[:, 1]  # padding
            pred_t3 = np.clip(model(torch.from_numpy(x).to(device)).cpu().numpy(), 0, 1)

            # Step 2: T1,T2,pred_T3,pred_T3 → predict T4
            x[:, 2] = pred_t3
            x[:, 3] = pred_t3
            pred_t4 = np.clip(model(torch.from_numpy(x).to(device)).cpu().numpy(), 0, 1)

            # Step 3: T2,pred_T3,pred_T4,pred_T4 → predict T5
            x[:, 0] = batch[:, 1]
            x[:, 1] = pred_t3
            x[:, 2] = pred_t4
            x[:, 3] = pred_t4
            pred_t5 = np.clip(model(torch.from_numpy(x).to(device)).cpu().numpy(), 0, 1)
            preds_3step.append(pred_t5)

    preds_3step = np.concatenate(preds_3step)
    r3 = evaluate(preds_3step, targets)
    print(f"  Overall R²={r3['overall']['r2']:.4f}, MAE={r3['overall']['mae']:.4f}")
    all_results['3_step'] = r3

    # ===== Baselines for comparison =====
    # Persistence baselines
    persist_1 = test_data[:, 3]  # T4→T5
    persist_2 = test_data[:, 2]  # T3→T5
    persist_3 = test_data[:, 1]  # T2→T5

    all_results['persist_1step'] = evaluate(persist_1, targets)
    all_results['persist_2step'] = evaluate(persist_2, targets)
    all_results['persist_3step'] = evaluate(persist_3, targets)

    print(f"\n===== Persistence Baselines =====")
    print(f"  1-step (T4): R²={all_results['persist_1step']['overall']['r2']:.4f}")
    print(f"  2-step (T3): R²={all_results['persist_2step']['overall']['r2']:.4f}")
    print(f"  3-step (T2): R²={all_results['persist_3step']['overall']['r2']:.4f}")

    # Save
    with open(RESULTS / "tables" / "multistep_prediction.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: multistep_prediction.json")

    # Summary table
    print(f"\n{'Method':<25} {'1-step R²':>12} {'2-step R²':>12} {'3-step R²':>12}")
    print("-" * 65)
    print(f"{'ConvLSTM':<25} {r1['overall']['r2']:>12.4f} {r2['overall']['r2']:>12.4f} {r3['overall']['r2']:>12.4f}")
    print(f"{'Persistence':<25} {all_results['persist_1step']['overall']['r2']:>12.4f} "
          f"{all_results['persist_2step']['overall']['r2']:>12.4f} "
          f"{all_results['persist_3step']['overall']['r2']:>12.4f}")


if __name__ == "__main__":
    main()
