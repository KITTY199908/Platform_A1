"""通用分段 hinge 参数优化引擎。

输入参数矩阵格式：
    [b, s1...sS, k1...k(S-1)]

参数文件列数决定分段数：
    columns = 2 * S
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau


NUM_CHANNELS = 192
ADC_MAX_VALUE = 4095.0
EPOCHS = 5000
LEARNING_RATE = 0.03
REGULARIZATION = 1e-6
N_STARTS = 10
WARMUP_RATIO = 0.1
FREEZE_K_RATIO = 0.3
EVAL_EVERY = 100
LBFGS_STEPS = 60
VAL_RATIO = 0.2
PATIENCE = 10
MIN_K_GAP = 25
RANDOM_SEED = 42
GROUP_LOW_FORCE_THRESHOLD = 0.15
GROUP_MIN_REST_SAMPLES = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# 手动配置：修改分段数后，只需修改 DEFAULT_INITIAL_PARAMS_CSV
# 例如 8段 -> initial_params_192x16.csv
#      10段 -> initial_params_192x20.csv
# ============================================================================
DEFAULT_INITIAL_PARAMS_CSV = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\initial_params_192x20.csv"
)
DEFAULT_TRAINING_DATA_CSV = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\training_data.csv"
)

# 数据读取
def parameter_columns(num_segments):
    return (
        ["b"]
        + [f"s{i}" for i in range(1, num_segments + 1)]
        + [f"k{i}" for i in range(1, num_segments)]
    )


def read_csv_auto_encoding(path, **kwargs):
    errors = []
    for encoding in ("utf-8-sig", "gbk", "utf-8"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except Exception as exc:
            errors.append(f"{encoding}: {exc}")
    raise RuntimeError(
        f"无法读取文件：{path}\n" + "\n".join(errors)
    )


def load_initial_params(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"找不到初始参数矩阵：{path}\n"
            "请先运行 Q7_to_initial_params_192.m。"
        )
    df = read_csv_auto_encoding(path)
    params = df.apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float32).copy()

    if params.shape[0] != NUM_CHANNELS:
        raise ValueError(
            f"参数矩阵应有{NUM_CHANNELS}行，实际为{params.shape[0]}行。"
        )
    if params.shape[1] < 2 or params.shape[1] % 2 != 0:
        raise ValueError(
            "参数矩阵列数必须为 2×分段数，"
            f"当前为{params.shape[1]}列。"
        )
    if not np.all(np.isfinite(params)):
        raise ValueError("参数矩阵中存在 NaN/Inf。")

    num_segments = params.shape[1] // 2
    if np.any(params[:, 1:1 + num_segments] <= 0):
        raise ValueError("所有分段斜率必须大于0。")
    if np.any(np.diff(params[:, 1 + num_segments:], axis=1) <= 0):
        raise ValueError("所有拐点必须严格递增。")

    params[:, 0] = 0.0
    return params.copy(), num_segments


def load_training_data(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到训练数据：{path}")
    df = read_csv_auto_encoding(path)
    split_columns = [str(column).strip() for column in df.columns]

    if split_columns[:4] == ["split", "source_row", "true_force_N", "pred_force_N"]:
        raise ValueError(
            "输入文件看起来是预测结果，不是原始训练数据。"
        )

    expected_columns = NUM_CHANNELS + 1
    if df.shape[1] < expected_columns:
        raise ValueError(
            f"训练数据至少需要{expected_columns}列，实际为{df.shape[1]}列。"
        )

    y = pd.to_numeric(
        df.iloc[:, 0], errors="coerce"
    ).to_numpy(dtype=np.float32)
    X = df.iloc[:, 1:1 + NUM_CHANNELS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float32)
    valid_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    source_rows = np.flatnonzero(valid_mask) + 2

    X = X[valid_mask]
    y = y[valid_mask]
    if len(y) < 10:
        raise ValueError(f"有效样本只有{len(y)}条，至少需要10条。")

    print(f"有效样本：{len(y)}")
    print(f"X形状：{X.shape}")
    print(f"力值范围：{y.min():.6f} ~ {y.max():.6f} N")
    print(f"ADC范围：{X.min():.3f} ~ {X.max():.3f}")
    return X, y, source_rows

# 加载片段划分
def build_loading_groups(y):
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    low_force = y <= GROUP_LOW_FORCE_THRESHOLD
    transitions = np.diff(np.r_[False, low_force, False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)

    boundaries = [0]
    boundaries.extend(
        int(start)
        for start, end in zip(starts, ends)
        if end - start >= GROUP_MIN_REST_SAMPLES
    )
    boundaries.append(len(y))
    boundaries = sorted(set(boundaries))

    groups = [
        np.arange(boundaries[i], boundaries[i + 1], dtype=np.int64)
        for i in range(len(boundaries) - 1)
    ]
    return [group for group in groups if len(group) > 0]


def split_train_validation(y, val_ratio, rng, split_mode):
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    n_samples = len(y)
    if split_mode == "random":
        indices = rng.permutation(n_samples)
        n_val = max(2, int(val_ratio * n_samples))
        n_val = min(n_val, n_samples - 1)
        return indices[n_val:], indices[:n_val], {"mode": "random"}

    groups = build_loading_groups(y)
    if len(groups) < 2:
        raise ValueError("只识别到1个连续加载片段，无法进行分组验证。")

    force_bins = np.digitize(y, [1.0, 5.0, 15.0])
    total_bin_counts = np.bincount(force_bins, minlength=4)
    group_bin_counts = np.zeros((len(groups), 4), dtype=np.int64)
    group_sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
    for i, group in enumerate(groups):
        group_bin_counts[i] = np.bincount(
            force_bins[group], minlength=4
        )

    target_bin_counts = float(val_ratio) * total_bin_counts
    target_size = float(val_ratio) * n_samples
    target_group_count = max(1, int(round(float(val_ratio) * len(groups))))
    min_groups = max(1, target_group_count - 2)
    max_groups = min(len(groups) - 1, target_group_count + 3)

    selection_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
    selection_rng = np.random.default_rng(selection_seed)
    trials = max(300, min(1500, 40 * len(groups)))
    best_score = float("inf")
    best_indices = None

    for group_count in range(min_groups, max_groups + 1):
        for _ in range(trials):
            candidate = selection_rng.choice(
                len(groups), size=group_count, replace=False
            )
            counts = group_bin_counts[candidate].sum(axis=0)
            size = group_sizes[candidate].sum()
            bin_error = np.sum(
                np.abs(counts - target_bin_counts)
                / np.maximum(target_bin_counts, 1.0)
            )
            size_error = abs(size - target_size) / max(target_size, 1.0)
            rare_miss = np.sum(
                (target_bin_counts >= 5.0) & (counts == 0)
            )
            score = bin_error + size_error + 2.0 * rare_miss
            if score < best_score:
                best_score = score
                best_indices = candidate

    selected = np.zeros(len(groups), dtype=bool)
    selected[best_indices] = True
    val_idx = np.sort(
        np.concatenate([groups[i] for i in np.flatnonzero(selected)])
    )
    train_mask = np.ones(n_samples, dtype=bool)
    train_mask[val_idx] = False
    return np.flatnonzero(train_mask), val_idx, {
        "mode": "group",
        "n_groups": len(groups),
        "n_val_groups": int(selected.sum()),
    }

# 分段 Hinge 模型
class VariableSegmentHinge(nn.Module):
    def __init__(self, init_params, anchor_params=None):
        super().__init__()
        init = np.asarray(init_params, dtype=np.float32)
        if init.ndim != 2 or init.shape[1] % 2 != 0:
            raise ValueError(f"参数矩阵形状无效：{init.shape}")

        self.num_segments = init.shape[1] // 2
        self.num_params = init.shape[1]
        if anchor_params is None:
            anchor_params = init
        anchor = np.asarray(anchor_params, dtype=np.float32)
        if anchor.shape != init.shape:
            raise ValueError("正则锚点与初始参数形状不一致。")

        unconstrained = np.empty(init.shape, dtype=np.float64)
        eps = 1e-6
        slope_end = 1 + self.num_segments
        for i in range(1, slope_end):
            value = np.clip(init[:, i], eps, None)
            unconstrained[:, i] = value + np.log(-np.expm1(-value))
        for i in range(slope_end, self.num_params):
            probability = np.clip(
                init[:, i] / ADC_MAX_VALUE,
                eps,
                1.0 - eps,
            )
            unconstrained[:, i] = np.log(
                probability / (1.0 - probability)
            )
        unconstrained[:, 0] = 0.0

        self.register_buffer(
            "anchor", torch.tensor(anchor, dtype=torch.float32)
        )
        self.params = nn.ParameterList([
            nn.Parameter(
                torch.tensor(unconstrained[:, i], dtype=torch.float32)
            )
            for i in range(self.num_params)
        ])
        self.params[0].requires_grad = False

    def constrained(self):
        slope_end = 1 + self.num_segments
        slopes = [
            torch.nn.functional.softplus(self.params[i]) + 1e-6
            for i in range(1, slope_end)
        ]
        knots = [
            ADC_MAX_VALUE * torch.sigmoid(self.params[i])
            for i in range(slope_end, self.num_params)
        ]
        return slopes, knots

    def forward(self, x):
        slopes, knots = self.constrained()
        slopes = [value.unsqueeze(0) for value in slopes]
        knots = [value.unsqueeze(0) for value in knots]
        xp = torch.relu(x)
        raw = slopes[0] * xp
        for segment in range(1, self.num_segments):
            raw = raw + (
                slopes[segment] - slopes[segment - 1]
            ) * torch.relu(xp - knots[segment - 1])
        return torch.clamp(raw, min=0.0)

    def get_params(self):
        with torch.no_grad():
            slopes, knots = self.constrained()
            zeros = torch.zeros_like(slopes[0])
            return torch.stack(
                [zeros, *slopes, *knots], dim=1
            ).cpu().numpy()

    def reg_loss(self, weight):
        slopes, knots = self.constrained()
        current = torch.stack([*slopes, *knots], dim=1)
        target = self.anchor[:, 1:]
        return weight * sum(
            torch.mean((current[:, i] - target[:, i]) ** 2)
            for i in range(current.shape[1])
        )

# 损失函数
class GenericOptimizer:
    def __init__(
        self,
        X,
        y,
        source_rows,
        init_params,
        epochs,
        lr,
        reg,
        n_starts,
        split_mode,
        mse_mode,
        knot_order_weight,
        slope_order_weight,
    ):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.source_rows = np.asarray(source_rows, dtype=np.int64)
        self.init_params = np.asarray(init_params, dtype=np.float32)
        self.num_segments = self.init_params.shape[1] // 2
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_starts = int(n_starts)
        self.split_mode = split_mode
        self.mse_mode = mse_mode
        self.knot_order_weight = float(knot_order_weight)
        self.slope_order_weight = float(slope_order_weight)
        self.weights = None
        self.train_idx = None
        self.val_idx = None

    @staticmethod
    def evaluate_model(model, X, y, source_rows):
        model.eval()
        with torch.no_grad():
            x_tensor = torch.as_tensor(
                X, dtype=torch.float32, device=DEVICE
            )
            pred = model(x_tensor).sum(dim=1).cpu().numpy()
        y_true = np.asarray(y, dtype=np.float64)
        residual = pred - y_true
        ss_res = float(np.sum(residual ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        return {
            "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
            "MAE": float(np.mean(np.abs(residual))),
            "RMSE": float(np.sqrt(np.mean(residual ** 2))),
            "MaxError": float(np.max(np.abs(residual))),
            "predictions": pred,
            "true_values": y_true,
            "signed_errors": residual,
            "absolute_errors": np.abs(residual),
            "source_rows": np.asarray(source_rows, dtype=np.int64),
        }

    def _loss(self, model, X, Y, reg_value):
        ch_out = model(X)
        target = Y.squeeze(1)
        if self.mse_mode == "legacy":
            pred = ch_out.sum(dim=1, keepdim=True)
            force_weight = 1.0 / (target + 1.0)
            mse = torch.mean(
                (pred - Y) ** 2
                * force_weight
                * self.weights.unsqueeze(1)
            )
        else:
            pred = ch_out.sum(dim=1)
            force_weight = 1.0 / (target + 1.0)
            mse = torch.mean(
                (pred - target) ** 2
                * force_weight
                * self.weights
            )

        slopes, knots = model.constrained()
        knot_loss = torch.zeros((), device=DEVICE)
        if self.knot_order_weight > 0 and len(knots) > 1:
            knot_loss = self.knot_order_weight * sum(
                torch.relu(MIN_K_GAP - (knots[i + 1] - knots[i]))
                for i in range(len(knots) - 1)
            ).mean()

        slope_loss = torch.zeros((), device=DEVICE)
        if self.slope_order_weight > 0 and len(slopes) > 1:
            slope_loss = self.slope_order_weight * sum(
                torch.relu(
                    (slopes[i] - slopes[i + 1])
                    / (slopes[i] + slopes[i + 1] + 1e-8)
                )
                for i in range(len(slopes) - 1)
            ).mean()

        loss = (
            mse
            + knot_loss
            + slope_loss
            + model.reg_loss(reg_value)
        )
        return loss, mse, knot_loss, slope_loss

    def _train_one(self, X, Y, X_val, Y_val, init_params, start_idx):
        # 单起点训练
        model = VariableSegmentHinge(
            init_params,
            anchor_params=self.init_params,
        ).to(DEVICE)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(trainable, lr=self.lr, weight_decay=0.0)
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=20,
            threshold=1e-4,
            min_lr=1e-6,
        )

        freeze_until = int(FREEZE_K_RATIO * self.epochs)
        for parameter in model.params[1 + self.num_segments:]:
            parameter.requires_grad = False

        best_val_loss = float("inf")
        best_params = model.get_params()
        best_state = copy.deepcopy(model.state_dict())
        warmup_until = max(1, int(WARMUP_RATIO * self.epochs))
        no_improve = 0

        print(f"\n[起点 {start_idx + 1}] 开始{self.num_segments}段训练")
        for epoch in range(self.epochs):
            model.train()
            if epoch < warmup_until:
                cur_lr = self.lr * (epoch + 1) / warmup_until
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr

            if epoch == freeze_until:
                for parameter in model.params[1 + self.num_segments:]:
                    parameter.requires_grad = True
                for group in optimizer.param_groups:
                    group["lr"] = self.lr * 0.3

            optimizer.zero_grad(set_to_none=True)
            reg_value = self.reg
            if epoch / self.epochs > 0.3:
                decay = 1.0 - 0.9 * min(
                    1.0,
                    max(0.0, (epoch / self.epochs - 0.3) * 1.43),
                )
                reg_value = self.reg * decay

            loss, mse, knot_loss, slope_loss = self._loss(
                model, X, Y, reg_value
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step(loss.item())

            if epoch % EVAL_EVERY == 0 or epoch == self.epochs - 1:
                model.eval()
                with torch.no_grad():
                    val_pred = model(X_val).sum(dim=1)
                    val_loss = torch.mean(
                        (val_pred - Y_val.squeeze(1)) ** 2
                    ).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = model.get_params()
                    best_state = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1

                print(
                    f"[起点 {start_idx + 1}] "
                    f"epoch={epoch:5d}/{self.epochs} | "
                    f"loss={loss.item():.8e} | "
                    f"mse={mse.item():.8e} | "
                    f"knot={knot_loss.item():.8e} | "
                    f"slope={slope_loss.item():.8e} | "
                    f"val_mse={val_loss:.8e}"
                )
                if no_improve >= PATIENCE:
                    break

        model.load_state_dict(best_state)
        try:
            lbfgs_params = [
                p for p in model.parameters() if p.requires_grad
            ]
            lbfgs = optim.LBFGS(
                lbfgs_params,
                lr=0.1,
                max_iter=LBFGS_STEPS,
                line_search_fn="strong_wolfe",
            )

            def closure():
                lbfgs.zero_grad()
                loss, _, _, _ = self._loss(model, X, Y, self.reg)
                loss.backward()
                return loss

            lbfgs.step(closure)
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val).sum(dim=1)
                val_loss = torch.mean(
                    (val_pred - Y_val.squeeze(1)) ** 2
                ).item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_params = model.get_params()
                best_state = copy.deepcopy(model.state_dict())
        except Exception as exc:
            print(f"[起点 {start_idx + 1}] LBFGS失败：{exc}")

        model.load_state_dict(best_state)
        evaluation = {
            "all": self.evaluate_model(
                model, self.X, self.y, self.source_rows
            ),
            "train": self.evaluate_model(
                model,
                self.X[self.train_idx],
                self.y[self.train_idx],
                self.source_rows[self.train_idx],
            ),
            "validation": self.evaluate_model(
                model,
                self.X[self.val_idx],
                self.y[self.val_idx],
                self.source_rows[self.val_idx],
            ),
        }
        return best_params, best_val_loss, evaluation, best_state

    def run(self):
        # 多起点优化
        rng = np.random.default_rng(RANDOM_SEED)
        self.train_idx, self.val_idx, split_info = split_train_validation(
            self.y,
            VAL_RATIO,
            rng,
            self.split_mode,
        )
        print(
            f"训练集：{len(self.train_idx)}，验证集：{len(self.val_idx)}"
        )
        print(f"划分模式：{split_info}")

        X_train = self.X[self.train_idx]
        y_train = self.y[self.train_idx]
        X_val = self.X[self.val_idx]
        y_val = self.y[self.val_idx]

        X_t = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
        Y_t = torch.tensor(
            y_train, dtype=torch.float32, device=DEVICE
        ).unsqueeze(1)
        X_v = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
        Y_v = torch.tensor(
            y_val, dtype=torch.float32, device=DEVICE
        ).unsqueeze(1)

        hist_y, bin_edges = np.histogram(y_train, bins=50)
        bin_idx = np.clip(np.digitize(y_train, bin_edges) - 1, 0, 49)
        weights = 1.0 / (hist_y[bin_idx] + 1.0)
        weights = weights * len(weights) / weights.sum()
        self.weights = torch.tensor(
            weights, dtype=torch.float32, device=DEVICE
        )

        global_best = None
        slope_start = 1
        slope_end = 1 + self.num_segments
        knot_start = slope_end
        knot_end = self.init_params.shape[1]

        for start_idx in range(self.n_starts):
            init = self.init_params.copy()
            if start_idx > 0:
                init[:, knot_start:knot_end] += rng.uniform(
                    -300.0,
                    300.0,
                    size=(len(init), knot_end - knot_start),
                )
                init[:, slope_start:slope_end] *= rng.uniform(
                    0.7,
                    1.3,
                    size=(len(init), slope_end - slope_start),
                )
                init[:, knot_start:knot_end] = np.clip(
                    init[:, knot_start:knot_end],
                    0.0,
                    ADC_MAX_VALUE,
                )
                for channel in range(len(init)):
                    knots = np.sort(init[channel, knot_start:knot_end])
                    for i in range(1, len(knots)):
                        if knots[i] - knots[i - 1] < MIN_K_GAP:
                            knots[i] = knots[i - 1] + MIN_K_GAP
                    init[channel, knot_start:knot_end] = np.clip(
                        knots, 0.0, ADC_MAX_VALUE
                    )

            params, val_loss, evaluation, state = self._train_one(
                X_t,
                Y_t,
                X_v,
                Y_v,
                init,
                start_idx,
            )
            if global_best is None or val_loss < global_best["val_loss"]:
                global_best = {
                    "params": params,
                    "val_loss": val_loss,
                    "evaluation": evaluation,
                    "start_idx": start_idx,
                    "model_state_dict": state,
                    "val_idx": self.val_idx,
                }
                print(
                    f"[多起点] 起点{start_idx + 1}刷新最佳，"
                    f"val_mse={val_loss:.8e}"
                )

        return global_best


def save_and_report(
    result,
    initial_params,
    num_segments,
    output_dir,
    profile_name,
):
    os.makedirs(output_dir, exist_ok=True)
    columns = parameter_columns(num_segments)
    params = np.asarray(result["params"], dtype=np.float32)
    params[:, 0] = 0.0
    slope_start = 1
    knot_start = 1 + num_segments
    params[:, slope_start:knot_start] = np.maximum(
        params[:, slope_start:knot_start], 1e-6
    )
    params[:, knot_start:] = np.clip(
        params[:, knot_start:], 0.0, ADC_MAX_VALUE
    )

    invalid_knot_channels = 0
    for channel in range(len(params)):
        if np.any(np.diff(params[channel, knot_start:]) <= 0):
            invalid_knot_channels += 1
            params[channel, knot_start:] = np.sort(
                params[channel, knot_start:]
            )
    if invalid_knot_channels > 0:
        print(
            f"[警告] {invalid_knot_channels}个通道优化后拐点失序，"
            "输出前已排序以保证下一阶段可继续优化。"
        )

    param_path = os.path.join(
        output_dir,
        f"optimized_params_192x{params.shape[1]}.csv",
    )
    pd.DataFrame(params, columns=columns).to_csv(
        param_path, index=False, encoding="utf-8-sig"
    )

    all_eval = result["evaluation"]["all"]
    train_eval = result["evaluation"]["train"]
    val_eval = result["evaluation"]["validation"]
    split_column = np.full(len(all_eval["true_values"]), "train")
    split_column[result["val_idx"]] = "validation"

    pred_path = os.path.join(output_dir, "training_predictions.csv")
    pd.DataFrame({
        "split": split_column,
        "source_row": all_eval["source_rows"],
        "true_force_N": all_eval["true_values"],
        "pred_force_N": all_eval["predictions"],
        "error_N": all_eval["signed_errors"],
        "abs_error_N": all_eval["absolute_errors"],
    }).to_csv(pred_path, index=False, encoding="utf-8-sig")

    saved_model = VariableSegmentHinge(
        params,
        anchor_params=initial_params,
    )
    checkpoint_path = os.path.join(
        output_dir, "model_checkpoint.pt"
    )
    torch.save({
        "profile": profile_name,
        "num_segments": num_segments,
        "input_params": torch.as_tensor(
            initial_params, dtype=torch.float32
        ).cpu(),
        "optimized_params": torch.as_tensor(
            params, dtype=torch.float32
        ).cpu(),
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in saved_model.state_dict().items()
        },
    }, checkpoint_path)

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump({
            "profile": profile_name,
            "num_segments": num_segments,
            "best_start": int(result["start_idx"] + 1),
            "best_validation_mse": float(result["val_loss"]),
        }, file, ensure_ascii=False, indent=2)

    def print_summary(name, item):
        print(
            f"{name}: R2={item['R2']:.8f} | "
            f"MAE={item['MAE']:.8f} N | "
            f"RMSE={item['RMSE']:.8f} N | "
            f"MaxError={item['MaxError']:.8f} N"
        )

    print("\n预测误差汇总")
    print_summary("总体", all_eval)
    print_summary("训练集", train_eval)
    print_summary("验证集", val_eval)

    top_count = min(10, len(all_eval["absolute_errors"]))
    top_indices = np.argsort(
        -all_eval["absolute_errors"], kind="stable"
    )[:top_count]
    print("\n最大10个预测误差")
    for rank, index in enumerate(top_indices, start=1):
        print(
            f"{rank:2d}. CSV行={all_eval['source_rows'][index]} | "
            f"split={split_column[index]} | "
            f"true={all_eval['true_values'][index]:.8f} N | "
            f"pred={all_eval['predictions'][index]:.8f} N | "
            f"error={all_eval['signed_errors'][index]:.8f} N | "
            f"abs_error={all_eval['absolute_errors'][index]:.8f} N"
        )

    print(f"\n优化参数：{param_path}")
    print(f"预测结果：{pred_path}")
    print(f"检查点：{checkpoint_path}")
    print(f"配置指标：{metrics_path}")


def run_optimizer(
    profile_name,
    description,
    default_output,
    default_split_mode,
    mse_mode,
    knot_order_weight,
    slope_order_weight,
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--init-params",
        default=DEFAULT_INITIAL_PARAMS_CSV,
        help=f"初始参数CSV绝对路径，当前配置：{DEFAULT_INITIAL_PARAMS_CSV}",
    )
    parser.add_argument(
        "--data",
        default=DEFAULT_TRAINING_DATA_CSV,
        help=f"训练数据CSV绝对路径，当前配置：{DEFAULT_TRAINING_DATA_CSV}",
    )
    parser.add_argument("--out", default=default_output)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--reg", type=float, default=REGULARIZATION)
    parser.add_argument("--starts", type=int, default=N_STARTS)
    parser.add_argument(
        "--split-mode",
        choices=("group", "random"),
        default=default_split_mode,
    )
    args = parser.parse_args()

    if args.epochs <= 0 or args.lr <= 0 or args.starts <= 0 or args.reg < 0:
        raise ValueError("epochs、lr、starts必须大于0，reg不能小于0。")

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    init_params, num_segments = load_initial_params(args.init_params)
    X, y, source_rows = load_training_data(args.data)
    if X.shape[1] != init_params.shape[0]:
        raise ValueError(
            f"训练数据通道数{X.shape[1]}与参数行数"
            f"{init_params.shape[0]}不一致。"
        )

    print(
        f"{profile_name}: {num_segments}段 hinge | "
        f"输入参数形状={init_params.shape}"
    )
    start = time.time()
    worker = GenericOptimizer(
        X=X,
        y=y,
        source_rows=source_rows,
        init_params=init_params,
        epochs=args.epochs,
        lr=args.lr,
        reg=args.reg,
        n_starts=args.starts,
        split_mode=args.split_mode,
        mse_mode=mse_mode,
        knot_order_weight=knot_order_weight,
        slope_order_weight=slope_order_weight,
    )
    result = worker.run()
    save_and_report(
        result,
        init_params,
        num_segments,
        args.out,
        profile_name,
    )
    print(f"总耗时：{time.time() - start:.2f}秒")
