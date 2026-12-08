"""
在 B_model.py 的 hinge 参数模型上增加 CNN 残差修正器。

两种模式：
  residual: CNN 只输出一个总力残差。
  spatial : CNN 输出一个 16x12 的软空间残差分配图，其逐元素和等于总力残差。

空间模式仍然是“总力监督”，因此它不能恢复真实的空间力标签，只能学习
一个在空间上平滑、且与总力残差一致的分配图。
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from B_model import (
    ADC_MAX_VALUE,
    DEVICE,
    GROUP_MIN_REST_SAMPLES,
    GROUP_LOW_FORCE_THRESHOLD,
    NUM_CHANNELS,
    RANDOM_SEED,
    VAL_RATIO,
    load_q7_initial_params,
    load_training_data,
    read_csv_auto_encoding,
    split_train_validation,
)


PARAM_COLUMNS = ["b", "s1", "s2", "s3", "s4", "k1", "k2", "k3"]
GRID_ROWS = 16
GRID_COLS = 12
CNN_EPOCHS = 300
CNN_BATCH_SIZE = 128
CNN_LR = 1e-3
CNN_WEIGHT_DECAY = 1e-4
CNN_DROPOUT = 0.10
CNN_PATIENCE = 30
CNN_RESIDUAL_MAX_N = 2.0
CNN_RESIDUAL_PENALTY = 0.01
CNN_SPATIAL_SMOOTHNESS = 1e-3


def load_hinge_params(path):
    """读取 B_model.py 输出的 optimized_params_192x8.csv。"""
    df = read_csv_auto_encoding(path)
    missing = [column for column in PARAM_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"参数文件缺少列：{missing}")

    params = df[PARAM_COLUMNS].to_numpy(dtype=np.float32)
    if params.shape != (NUM_CHANNELS, 8):
        raise ValueError(
            f"参数形状应为 {(NUM_CHANNELS, 8)}，实际为 {params.shape}"
        )
    if not np.all(np.isfinite(params)):
        raise ValueError("参数文件中存在 NaN/Inf。")

    params[:, 0] = 0.0
    params[:, 1:5] = np.maximum(params[:, 1:5], 1e-6)
    params[:, 5:8] = np.clip(params[:, 5:8], 0.0, ADC_MAX_VALUE)
    return params


class FixedHingeModel(nn.Module):
    """固定参数的 hinge 模型，用于提供不参与 CNN 训练的基准预测。"""

    def __init__(self, params):
        super().__init__()
        params = torch.as_tensor(params, dtype=torch.float32).clone()
        self.register_buffer("params", params)

    def forward(self, x):
        b = self.params[:, 0].unsqueeze(0)
        s1, s2, s3, s4 = [
            self.params[:, i].unsqueeze(0) for i in range(1, 5)
        ]
        k1, k2, k3 = [
            self.params[:, i].unsqueeze(0) for i in range(5, 8)
        ]

        xp = torch.relu(x)
        raw = (
            b
            + s1 * xp
            + (s2 - s1) * torch.relu(xp - k1)
            + (s3 - s2) * torch.relu(xp - k2)
            + (s4 - s3) * torch.relu(xp - k3)
        )
        return torch.clamp(raw, min=0.0)


class ResidualCNN(nn.Module):
    """小型全卷积网络，保留 16x12 的空间结构。"""

    def __init__(self, mode, residual_max_n, dropout):
        super().__init__()
        self.mode = mode
        self.residual_max_n = float(residual_max_n)

        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.force_head = nn.Sequential(
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, kernel_size=1),
        )
        self.map_head = nn.Conv2d(16, 1, kernel_size=1)

        # 初始残差严格为0，训练从原始hinge模型开始。
        nn.init.zeros_(self.force_head[-1].weight)
        nn.init.zeros_(self.force_head[-1].bias)
        nn.init.zeros_(self.map_head.weight)
        nn.init.zeros_(self.map_head.bias)

    def forward(self, x_grid):
        features = self.features(x_grid)
        if self.mode == "residual":
            force_logit = self.force_head(features).mean(dim=(1, 2, 3))
            residual_total = self.residual_max_n * torch.tanh(force_logit)
            return residual_total, None

        # 每个电极的最大残差为 residual_max / 192。所有电极同号且同时
        # 饱和时，总残差上限才是 residual_max，避免空间图任意放大总量。
        channel_scale = self.residual_max_n / NUM_CHANNELS
        spatial_map = channel_scale * torch.tanh(
            self.map_head(features).squeeze(1)
        )
        residual_total = spatial_map.sum(dim=(1, 2))
        return residual_total, spatial_map


def adc_to_grid(x):
    """将 [B,192] ADC 转为归一化的 [B,1,16,12]。"""
    x = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
    grid = x.reshape(-1, GRID_ROWS, GRID_COLS)
    grid = torch.log1p(torch.clamp(grid, min=0.0))
    grid = grid / np.log1p(ADC_MAX_VALUE)
    return grid.unsqueeze(1)


def make_sample_weights(y_train):
    hist_y, bin_edges = np.histogram(y_train, bins=50)
    bin_idx = np.clip(np.digitize(y_train, bin_edges) - 1, 0, 49)
    weights = 1.0 / (hist_y[bin_idx] + 1.0)
    weights = weights * len(weights) / weights.sum()
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residual = y_pred - y_true
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0,
        "MAE_N": float(np.mean(np.abs(residual))),
        "RMSE_N": float(np.sqrt(np.mean(residual ** 2))),
        "P95_abs_error_N": float(np.percentile(np.abs(residual), 95)),
        "Max_abs_error_N": float(np.max(np.abs(residual))),
        "bias_N": float(np.mean(residual)),
    }


def cnn_loss(
    model,
    x_batch,
    base_pred,
    target,
    sample_weights,
    residual_penalty,
    spatial_smoothness,
):
    residual_total, spatial_map = model(x_batch)
    pred = base_pred + residual_total
    force_weight = 1.0 / (target + 1.0)
    mse = torch.mean(
        (pred - target) ** 2 * force_weight * sample_weights
    )

    residual_reg = residual_penalty * torch.mean(
        (residual_total / model.residual_max_n) ** 2
    )
    spatial_reg = torch.zeros((), device=DEVICE)
    if spatial_map is not None:
        channel_scale = model.residual_max_n / NUM_CHANNELS
        normalized_map = spatial_map / channel_scale
        smooth_h = (
            normalized_map[:, 1:, :] - normalized_map[:, :-1, :]
        ) ** 2
        smooth_w = (
            normalized_map[:, :, 1:] - normalized_map[:, :, :-1]
        ) ** 2
        spatial_reg = spatial_smoothness * (
            smooth_h.mean() + smooth_w.mean()
        )

    loss = mse + residual_reg + spatial_reg
    return loss, mse, residual_reg, spatial_reg, pred, residual_total, spatial_map


def evaluate(
    model,
    x_grid,
    base_pred,
    target,
    indices=None,
    batch_size=512,
):
    model.eval()
    if indices is None:
        indices = np.arange(len(target))
    indices = np.asarray(indices)

    predictions = []
    residuals = []
    spatial_maps = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            idx_tensor = torch.as_tensor(batch_idx, device=DEVICE)
            x_batch = x_grid.index_select(0, idx_tensor)
            base_batch = base_pred.index_select(0, idx_tensor)
            residual_total, spatial_map = model(x_batch)
            predictions.append((base_batch + residual_total).cpu().numpy())
            residuals.append(residual_total.cpu().numpy())
            if spatial_map is not None:
                spatial_maps.append(spatial_map.cpu().numpy())

    pred = np.concatenate(predictions)
    residual = np.concatenate(residuals)
    maps = np.concatenate(spatial_maps) if spatial_maps else None
    return pred, residual, maps


def run_training(args, x_grid, base_pred_tensor, y_tensor, train_idx, val_idx):
    model = ResidualCNN(
        mode=args.cnn_mode,
        residual_max_n=args.residual_max,
        dropout=args.dropout,
    ).to(DEVICE)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=10,
        threshold=1e-4,
        min_lr=1e-6,
    )
    weights_train = make_sample_weights(
        y_tensor[train_idx].cpu().numpy()
    )

    best_val_loss = float("inf")
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    no_improve = 0
    rng = np.random.default_rng(args.seed)

    x_train = x_grid[train_idx]
    base_train = base_pred_tensor[train_idx]
    y_train = y_tensor[train_idx]
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_idx))
        epoch_losses = []

        for start in range(0, len(order), args.batch_size):
            local_idx = order[start:start + args.batch_size]
            batch_idx = torch.as_tensor(local_idx, device=DEVICE)
            loss, _, _, _, _, _, _ = cnn_loss(
                model,
                x_train.index_select(0, batch_idx),
                base_train.index_select(0, batch_idx),
                y_train.index_select(0, batch_idx),
                weights_train.index_select(0, batch_idx),
                args.residual_penalty,
                args.spatial_smoothness,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        val_pred, _, _ = evaluate(
            model, x_grid, base_pred_tensor, y_tensor, val_idx
        )
        val_mse = float(np.mean(
            (val_pred - y_tensor[val_idx].cpu().numpy()) ** 2
        ))
        scheduler.step(val_mse)

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 0 or epoch % 10 == 0 or epoch == args.epochs - 1:
            print(
                f"epoch={epoch:4d}/{args.epochs} | "
                f"train_loss={np.mean(epoch_losses):.8e} | "
                f"val_mse={val_mse:.8e} | best={best_val_loss:.8e} | "
                f"lr={optimizer.param_groups[0]['lr']:.3e}"
            )

        if no_improve >= args.patience:
            print(f"验证集连续{args.patience}轮未改善，提前停止。")
            break

    model.load_state_dict(best_state)
    return model, best_val_loss


def save_results(
    args,
    model,
    hinge_params,
    y,
    base_pred,
    corrected_pred,
    residuals,
    spatial_maps,
    split_ids,
    train_idx,
    val_idx,
):
    os.makedirs(args.out, exist_ok=True)

    checkpoint_path = os.path.join(args.out, "cnn_residual_model.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mode": args.cnn_mode,
            "residual_max": args.residual_max,
            "dropout": args.dropout,
            "grid_rows": GRID_ROWS,
            "grid_cols": GRID_COLS,
            "hinge_params": torch.as_tensor(
                hinge_params, dtype=torch.float32
            ).cpu(),
        },
        checkpoint_path,
    )

    pred_path = os.path.join(args.out, "cnn_predictions.csv")
    pd.DataFrame({
        "split": split_ids,
        "true_force_N": y,
        "hinge_force_N": base_pred,
        "cnn_residual_N": residuals,
        "corrected_force_N": corrected_pred,
        "hinge_error_N": base_pred - y,
        "corrected_error_N": corrected_pred - y,
    }).to_csv(pred_path, index=False, encoding="utf-8-sig")

    if spatial_maps is not None:
        spatial_path = os.path.join(
            args.out, "cnn_spatial_residual_16x12.csv"
        )
        flat_maps = spatial_maps.reshape(len(spatial_maps), NUM_CHANNELS)
        columns = [
            f"residual_{i // GRID_COLS}_{i % GRID_COLS}"
            for i in range(NUM_CHANNELS)
        ]
        spatial_data = {
            "sample_index": np.arange(len(flat_maps)),
            "split": split_ids,
            "true_force_N": y,
            "hinge_force_N": base_pred,
            "cnn_residual_N": residuals,
        }
        spatial_data.update({
            column: flat_maps[:, i]
            for i, column in enumerate(columns)
        })
        pd.DataFrame(spatial_data).to_csv(
            spatial_path, index=False, encoding="utf-8-sig"
        )
    else:
        spatial_path = None

    all_metrics = {
        "base_all": compute_metrics(y, base_pred),
        "corrected_all": compute_metrics(y, corrected_pred),
        "base_train": compute_metrics(y[train_idx], base_pred[train_idx]),
        "corrected_train": compute_metrics(
            y[train_idx], corrected_pred[train_idx]
        ),
        "base_val": compute_metrics(y[val_idx], base_pred[val_idx]),
        "corrected_val": compute_metrics(
            y[val_idx], corrected_pred[val_idx]
        ),
    }
    all_metrics["best_val_mse"] = float(np.mean(
        (corrected_pred[val_idx] - y[val_idx]) ** 2
    ))

    metrics_path = os.path.join(args.out, "cnn_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(all_metrics, file, ensure_ascii=False, indent=2)

    config_path = os.path.join(args.out, "cnn_config.json")
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump({
            "cnn_mode": args.cnn_mode,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "residual_max_n": args.residual_max,
            "residual_penalty": args.residual_penalty,
            "spatial_smoothness": args.spatial_smoothness,
            "seed": args.seed,
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
        }, file, ensure_ascii=False, indent=2)

    print("\n结果")
    print(f"基准 hinge 验证集：{all_metrics['base_val']}")
    print(f"CNN 修正后验证集：{all_metrics['corrected_val']}")
    print(f"模型：{checkpoint_path}")
    print(f"预测：{pred_path}")
    print(f"指标：{metrics_path}")
    if spatial_path is not None:
        print(f"空间残差：{spatial_path}")


def main():
    parser = argparse.ArgumentParser(
        description="为 hinge 标定模型添加 CNN 残差修正器"
    )
    parser.add_argument(
        "--params",
        default=r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\optimization_debug\optimized_params_192x8.csv",
    )
    parser.add_argument(
        "--q7",
        default=r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\Q7.csv",
    )
    parser.add_argument(
        "--data",
        default=r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\training_data.csv",
    )
    parser.add_argument(
        "--out",
        default=r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\optimization_debug_cnn",
    )
    parser.add_argument(
        "--cnn-mode",
        choices=("residual", "spatial"),
        default="spatial",
    )
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=CNN_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=CNN_LR)
    parser.add_argument("--weight-decay", type=float, default=CNN_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=CNN_DROPOUT)
    parser.add_argument("--patience", type=int, default=CNN_PATIENCE)
    parser.add_argument("--residual-max", type=float, default=CNN_RESIDUAL_MAX_N)
    parser.add_argument(
        "--residual-penalty",
        type=float,
        default=CNN_RESIDUAL_PENALTY,
    )
    parser.add_argument(
        "--spatial-smoothness",
        type=float,
        default=CNN_SPATIAL_SMOOTHNESS,
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--allow-q7-fallback",
        action="store_true",
        help="找不到优化参数文件时，从Q7参数开始训练CNN",
    )
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.lr <= 0:
        raise ValueError("epochs、batch-size、lr必须大于0。")
    if args.residual_max <= 0:
        raise ValueError("residual-max必须大于0。")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("dropout必须在[0,1)内。")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if os.path.isfile(args.params):
        hinge_params = load_hinge_params(args.params)
        print(f"加载hinge参数：{args.params}")
    elif args.allow_q7_fallback:
        hinge_params = load_q7_initial_params(args.q7)
        print("[警告] 未找到优化参数，使用Q7作为冻结基准。")
    else:
        raise FileNotFoundError(
            f"找不到hinge优化参数：{args.params}\n"
            "请先运行B_model.py，或增加--allow-q7-fallback。"
        )

    X, y = load_training_data(args.data)
    train_idx, val_idx, split_info = split_train_validation(
        y,
        VAL_RATIO,
        rng,
        "group",
    )
    print(
        f"训练集：{len(train_idx)}，验证集：{len(val_idx)}，"
        f"分组：{split_info['n_groups']}个片段/"
        f"{split_info['n_val_groups']}个验证片段"
    )

    x_grid = adc_to_grid(X)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=DEVICE)

    hinge_model = FixedHingeModel(hinge_params).to(DEVICE)
    hinge_model.eval()
    with torch.no_grad():
        base_pred = hinge_model(
            torch.tensor(X, dtype=torch.float32, device=DEVICE)
        ).sum(dim=1)
    base_pred_np = base_pred.cpu().numpy()

    print(
        f"基准hinge全数据MAE={compute_metrics(y, base_pred_np)['MAE_N']:.6f} N"
    )
    start_time = time.time()
    model, _ = run_training(
        args,
        x_grid,
        base_pred,
        y_tensor,
        train_idx,
        val_idx,
    )
    print(f"CNN训练耗时：{time.time() - start_time:.2f}秒")

    corrected_pred, residuals, spatial_maps = evaluate(
        model,
        x_grid,
        base_pred,
        y_tensor,
    )
    split_ids = np.full(len(y), "train", dtype=object)
    split_ids[val_idx] = "val"

    save_results(
        args,
        model,
        hinge_params,
        y,
        base_pred_np,
        corrected_pred,
        residuals,
        spatial_maps,
        split_ids,
        train_idx,
        val_idx,
    )


if __name__ == "__main__":
    main()
