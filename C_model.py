'''
Q7.CSV初始化参数模型



'''


import os
import copy
import time
import traceback
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau


# ============================================================
# 1. 文件路径与全局配置
# ============================================================

Q7_CSV_PATH = r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\Q7.csv"
TRAINING_CSV_PATH = r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\training_data.csv"

OUTPUT_DIR = r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\optimization_debug"

NUM_CHANNELS = 192
ADC_MAX_VALUE = 4095.0

# 优化超参数（与 A_all.py 默认设置一致）
EPOCHS = 5000
LEARNING_RATE = 0.03
REGULARIZATION = 0.000001
N_STARTS = 10              #起点数

# 训练策略
MIN_K_GAP = 25.0
SLOPE_ORDER_WEIGHT = 2.0
WARMUP_RATIO = 0.10
FREEZE_K_RATIO = 0.30
EVAL_EVERY = 100
LBFGS_STEPS = 60
VAL_RATIO = 0.20
PATIENCE = 10
SPLIT_MODE = "group"
GROUP_LOW_FORCE_THRESHOLD = 0.15
GROUP_MIN_REST_SAMPLES = 3

RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. CSV读取工具
# ============================================================

def read_csv_auto_encoding(path, **kwargs):
    """依次尝试常见编码读取 CSV。"""
    errors = []
    for encoding in ("utf-8-sig", "gbk", "utf-8"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except Exception as exc:
            errors.append(f"{encoding}: {exc}")
    raise RuntimeError(
        f"无法读取文件：{path}\n" + "\n".join(errors)
    )


def load_q7_initial_params(path):
    """
    按 A_all.py 中 HingeCalibration.load() 的规则读取 Q7.csv。

    输出参数列：
        [b, s1, s2, s3, s4, k1, k2, k3]

    注意：
        b 恒为0，不参与优化。
        Q7.csv 中斜率读取列索引 6、9、12、15。
        拐点优先读取列索引 1、2、3；若无有效值则反算。
    """
    print("\n" + "=" * 72)
    print("[步骤 1] 加载初始参数模型 Q7.csv")
    print("=" * 72)
    print(f"文件路径：{path}")

    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 Q7.csv：{path}")

    df = read_csv_auto_encoding(path, header=None, skiprows=1)

    if len(df) != NUM_CHANNELS:
        raise ValueError(
            f"Q7.csv 通道数应为 {NUM_CHANNELS}，实际读取到 {len(df)} 行。"
        )
    if df.shape[1] < 17:
        raise ValueError(
            f"Q7.csv 至少需要17列，实际只有 {df.shape[1]} 列。"
        )

    params = []
    eps = 1e-10

    for ch in range(len(df)):
        row = df.iloc[ch]

        s1 = float(row.iloc[6])
        s2 = float(row.iloc[9])
        s3 = float(row.iloc[12])
        s4 = float(row.iloc[15])

        # 根据相邻分段的斜率和截距反算拐点
        k1 = (
            (float(row.iloc[10]) - float(row.iloc[7])) / (s1 - s2)
            if abs(s1 - s2) > eps else 0.0
        )
        k2 = (
            (float(row.iloc[13]) - float(row.iloc[10])) / (s2 - s3)
            if abs(s2 - s3) > eps else 0.0
        )
        k3 = (
            (float(row.iloc[16]) - float(row.iloc[13])) / (s3 - s4)
            if abs(s3 - s4) > eps else 0.0
        )

        # 与原程序一致：若第1/2/3列存在有效拐点，则优先使用 CSV 中的拐点
        try:
            k1_csv = float(row.iloc[1])
            k2_csv = float(row.iloc[2])
            k3_csv = float(row.iloc[3])
            if k1_csv > 0 or k2_csv > 0 or k3_csv > 0:
                k1, k2, k3 = k1_csv, k2_csv, k3_csv
        except Exception:
            pass

        k1 = np.clip(k1, 0.0, ADC_MAX_VALUE)
        k2 = np.clip(k2, 0.0, ADC_MAX_VALUE)
        k3 = np.clip(k3, 0.0, ADC_MAX_VALUE)

        # b 恒为0
        params.append([0.0, s1, s2, s3, s4, k1, k2, k3])

    params = np.asarray(params, dtype=np.float32)

    if not np.all(np.isfinite(params)):
        bad = np.argwhere(~np.isfinite(params))
        raise ValueError(f"Q7.csv 参数中存在 NaN/Inf，位置示例：{bad[:10].tolist()}")

    print(f"初始参数矩阵形状：{params.shape}")
    print("参数列：[b, s1, s2, s3, s4, k1, k2, k3]")
    print(f"斜率范围：{params[:, 1:5].min():.8g} ~ {params[:, 1:5].max():.8g}")
    print(f"拐点范围：{params[:, 5:8].min():.3f} ~ {params[:, 5:8].max():.3f}")
    print(f"拐点间隔最小值：{np.diff(params[:, 5:8], axis=1).min():.3f}")

    return params


def load_training_data(path):
    """
    按 A_all.py 中 import_training_data() 的规则读取训练数据。

    第一列：压力机力值 force
    后续192列：ADC(0,0) ... ADC(15,11)
    """
    print("\n" + "=" * 72)
    print("[步骤 2] 加载训练数据 training_data.csv")
    print("=" * 72)
    print(f"文件路径：{path}")

    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到训练数据：{path}")

    df = read_csv_auto_encoding(path)
    df.columns = [str(c).strip() for c in df.columns]

    expected_cols = NUM_CHANNELS + 1
    if df.shape[1] < expected_cols:
        raise ValueError(
            f"训练数据列数不足：至少需要 {expected_cols} 列"
            f"（1列force + {NUM_CHANNELS}列ADC），实际 {df.shape[1]} 列。"
        )

    y = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=np.float32)
    X = df.iloc[:, 1:1 + NUM_CHANNELS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float32)

    valid_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    invalid_count = int((~valid_mask).sum())

    X = X[valid_mask]
    y = y[valid_mask]

    if len(y) < 10:
        raise ValueError(f"有效训练样本只有 {len(y)} 条，至少需要10条。")

    if np.any(y < 0):
        print("[警告] 训练数据中存在负力值，请检查压力机基线或数据格式。")

    print(f"原始数据行数：{len(df)}")
    print(f"剔除无效行数：{invalid_count}")
    print(f"有效样本数：{len(y)}")
    print(f"X形状：{X.shape}")
    print(f"y形状：{y.shape}")
    print(f"力值范围：{y.min():.6f} ~ {y.max():.6f} N")
    print(f"ADC范围：{X.min():.3f} ~ {X.max():.3f}")

    return X, y


def build_loading_groups(
    y,
    low_force_threshold=GROUP_LOW_FORCE_THRESHOLD,
    min_rest_samples=GROUP_MIN_REST_SAMPLES,
):
    """
    按连续加载片段分组。

    数据顺序被视为采集顺序；持续至少 min_rest_samples 个采样点的低力段
    被视为一次加载结束和下一次加载开始。这样同一加载过程中的相邻样本不会
    同时出现在训练集和验证集。
    """
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) == 0:
        return []

    low_force = y <= float(low_force_threshold)
    transitions = np.diff(np.r_[False, low_force, False].astype(np.int8))
    run_starts = np.flatnonzero(transitions == 1)
    run_ends = np.flatnonzero(transitions == -1)

    boundaries = [0]
    boundaries.extend(
        int(start)
        for start, end in zip(run_starts, run_ends)
        if end - start >= int(min_rest_samples)
    )
    boundaries.append(len(y))
    boundaries = sorted(set(boundaries))

    groups = [
        np.arange(boundaries[i], boundaries[i + 1], dtype=np.int64)
        for i in range(len(boundaries) - 1)
    ]
    return [group for group in groups if len(group) > 0]


def split_train_validation(
    y,
    val_ratio,
    rng,
    split_mode=SPLIT_MODE,
):
    """返回训练/验证索引；group 模式按完整加载片段进行分层划分。"""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    n_samples = len(y)
    if n_samples < 3:
        raise ValueError("有效样本少于3条，无法划分训练集和验证集。")

    if split_mode == "random":
        indices = rng.permutation(n_samples)
        n_val = max(2, int(val_ratio * n_samples))
        n_val = min(n_val, n_samples - 1)
        return indices[n_val:], indices[:n_val], {"mode": "random"}

    if split_mode != "group":
        raise ValueError(f"未知数据划分模式：{split_mode}")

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

    # 随机搜索若干个“完整片段子集”，同时匹配样本比例和力值分布。
    selection_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
    selection_rng = np.random.default_rng(selection_seed)
    trials_per_size = max(300, min(1500, 40 * len(groups)))
    best_score = float("inf")
    best_indices = None

    for group_count in range(min_groups, max_groups + 1):
        for _ in range(trials_per_size):
            candidate = selection_rng.choice(
                len(groups), size=group_count, replace=False
            )
            candidate_counts = group_bin_counts[candidate].sum(axis=0)
            candidate_size = group_sizes[candidate].sum()
            bin_error = np.sum(
                np.abs(candidate_counts - target_bin_counts)
                / np.maximum(target_bin_counts, 1.0)
            )
            size_error = abs(candidate_size - target_size) / max(target_size, 1.0)
            rare_bin_miss = np.sum(
                (target_bin_counts >= 5.0) & (candidate_counts == 0)
            )
            score = bin_error + size_error + 2.0 * rare_bin_miss
            if score < best_score:
                best_score = score
                best_indices = candidate

    if best_indices is None:
        raise RuntimeError("未能构造有效的分组验证集。")

    selected = np.zeros(len(groups), dtype=bool)
    selected[best_indices] = True

    val_idx = np.sort(
        np.concatenate([groups[i] for i in np.flatnonzero(selected)])
    )
    train_mask = np.ones(n_samples, dtype=bool)
    train_mask[val_idx] = False
    train_idx = np.flatnonzero(train_mask)

    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("分组划分产生了空训练集或空验证集。")

    return train_idx, val_idx, {
        "mode": "group",
        "n_groups": len(groups),
        "n_val_groups": int(selected.sum()),
    }


# ============================================================
# 3. 可学习分段线性模型
# ============================================================

class LearnableHingeModel(nn.Module):
    """
    可学习分段线性模型。

    单通道：
      f(x) = b + s1*x
             + (s2-s1)*ReLU(x-k1)
             + (s3-s2)*ReLU(x-k2)
             + (s4-s3)*ReLU(x-k3)

    所有通道力值求和，得到传感器合力。
    b 恒为0；斜率通过 Softplus 保证非负；损失中的相对软约束
    保持 s1 <= s2 <= s3 <= s4，用于表达 ADC(F) 饱和。
    拐点通过 Sigmoid 限制在 [0, ADC_MAX_VALUE]。
    """

    K_MAX = ADC_MAX_VALUE

    def __init__(self, init_params):
        super().__init__()

        init = np.asarray(init_params, dtype=np.float32)
        if init.ndim == 1:
            init = init.reshape(1, -1)

        if init.shape[1] != 8:
            raise ValueError(f"初始参数应为 N×8，当前形状为 {init.shape}")

        init_unconstrained = np.empty_like(init)
        eps = 1e-6

        # Softplus 的逆变换：log(exp(x)-1)，使用稳定形式
        for i in [1, 2, 3, 4]:
            v = np.clip(init[:, i], eps, None)        # 直接写死-后续优化
            init_unconstrained[:, i] = v + np.log(-np.expm1(-v))
        '''
        for i in [1, 2, 3, 4]:
            v = init[:, i]
            if not np.isfinite(v).all():
                raise ValueError(f"斜率{i}存在NaN或Inf")
            if np.any(v <= 0):
                raise ValueError(f"Q7中斜率{i}存在非正值")
            init_unconstrained[:, i] = (
                v + np.log(-np.expm1(-v))
            )
            '''


        # Sigmoid 的逆变换：log(p/(1-p))
        for i in [5, 6, 7]:
            p = np.clip(init[:, i] / self.K_MAX, eps, 1.0 - eps)
            init_unconstrained[:, i] = np.log(p / (1.0 - p))

        init_unconstrained[:, 0] = 0.0

        self.register_buffer("init", torch.tensor(init, dtype=torch.float32))
        self.params = nn.ParameterList([
            nn.Parameter(torch.tensor(init_unconstrained[:, i], dtype=torch.float32))
            for i in range(8)
        ])

        # b 固定为0
        self.params[0].requires_grad = False

    def _constrained(self):
        sp = torch.nn.functional.softplus
        eps = 1e-6

        b = torch.zeros_like(self.params[1])
        s1, s2, s3, s4 = [                                     #约束待加
            sp(self.params[i]) + eps for i in range(1, 5)
        ]

        k1 = self.K_MAX * torch.sigmoid(self.params[5])
        k2 = self.K_MAX * torch.sigmoid(self.params[6])
        k3 = self.K_MAX * torch.sigmoid(self.params[7])

        return b, s1, s2, s3, s4, k1, k2, k3

    def forward(self, x):
        b, s1, s2, s3, s4, k1, k2, k3 = self._constrained()

        b, s1, s2, s3, s4, k1, k2, k3 = [
            p.unsqueeze(0) for p in [b, s1, s2, s3, s4, k1, k2, k3]  #广播运算
        ]
        # ADC RELU 预处理
        xp = torch.relu(x)

        raw = (
            b + s1 * xp
            + (s2 - s1) * torch.relu(xp - k1)
            + (s3 - s2) * torch.relu(xp - k2)
            + (s4 - s3) * torch.relu(xp - k3)
        )

        return torch.clamp(raw, min=0.0)   #最小预测力大于0

    def get_params(self):
        with torch.no_grad():
            values = self._constrained()
            return np.array([
                p.detach().cpu().numpy() for p in values
            ]).T

    def reg_loss(self, lam=0.01):
        """约束优化后的参数不要偏离 Q7 初始参数过远；b 不参与。"""
        curr = self._constrained()
        return lam * sum(
            torch.mean((c - self.init[:, i]) ** 2)
            for i, c in enumerate(curr) if i != 0
        )


# ============================================================
# 4. 多起点优化线程（独立脚本中直接运行，不依赖GUI）
# ============================================================

class OptimWorker:
    MIN_K_GAP = MIN_K_GAP
    SLOPE_ORDER_WEIGHT = SLOPE_ORDER_WEIGHT
    WARMUP_RATIO = WARMUP_RATIO
    FREEZE_K_RATIO = FREEZE_K_RATIO
    EVAL_EVERY = EVAL_EVERY
    LBFGS_STEPS = LBFGS_STEPS
    VAL_RATIO = VAL_RATIO
    PATIENCE = PATIENCE

    def __init__(
        self,
        X,
        y,
        init_params,
        epochs,
        lr,
        reg,
        n_starts,
        split_mode=SPLIT_MODE,
        slope_order_weight=SLOPE_ORDER_WEIGHT,
    ):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.init_params = np.asarray(init_params, dtype=np.float32)
        self.epochs = int(epochs) #5000
        self.lr = float(lr)       #0.03
        self.reg = float(reg)     #e-6
        self.n_starts = int(n_starts)  #5
        self.split_mode = str(split_mode)
        self.slope_order_weight = float(slope_order_weight)
        self.weights = None

    @staticmethod
    def evaluate_model(model, X, y):
        model.eval()
        with torch.no_grad():   # 禁止梯度计算
            X_tensor = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
            ch_pred = model(X_tensor).cpu().numpy()
            pred = ch_pred.sum(axis=1)
            y_true = np.asarray(y)

            ss_res = np.sum((y_true - pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

            err = y_true - pred
            return {
                "R2": float(r2),
                "MAE": float(np.mean(np.abs(err))),
                "RMSE": float(np.sqrt(np.mean(err ** 2))),
                "MAPE": float(np.mean(np.abs(err / (y_true + 1e-8))) * 100),
                "MaxError": float(np.max(np.abs(err))),
                "predictions": pred,
                "true_values": y_true,
                "min_channel_force": float(ch_pred.min()),
            }

    def _loss(self, model, X, Y, reg_value):
        ch_out = model(X)
        pred = ch_out.sum(dim=1)
        target = Y.squeeze(1)

        force_weight = 1.0 / (target + 1.0)
        mse = torch.mean(
            (pred - target) ** 2
            * force_weight
            * self.weights
        )

        neg_penalty = torch.mean(torch.relu(-ch_out))

        _, s1, s2, s3, s4, k1, k2, k3 = model._constrained()
        order_loss = 5.0 * (
            torch.relu(self.MIN_K_GAP - (k2 - k1))
            + torch.relu(self.MIN_K_GAP - (k3 - k2))
        ).mean()

        # ADC(F) 饱和要求 dADC/dF 随力递减，即反向标定 dF/dADC
        # 的斜率不递减：s1 <= s2 <= s3 <= s4。这里使用相对软约束。
        eps = 1e-8
        slope_violation = (
            torch.relu((s1 - s2) / (s1 + s2 + eps))
            + torch.relu((s2 - s3) / (s2 + s3 + eps))
            + torch.relu((s3 - s4) / (s3 + s4 + eps))
        ).mean()
        slope_order_loss = self.slope_order_weight * slope_violation

        loss = (
            mse
            + 2.0 * neg_penalty
            + order_loss
            + slope_order_loss
            + model.reg_loss(reg_value)
        )
        return loss, mse, order_loss, slope_order_loss

    def _train_one(self, X, Y, X_val, Y_val, init_params, start_idx):
        model = LearnableHingeModel(init_params).to(DEVICE)

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(trainable, lr=self.lr, weight_decay=0.0)

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=20,
            threshold=1e-4,
            min_lr=1e-6
        )

        # 第一阶段冻结拐点，只优化斜率
        freeze_until = int(self.FREEZE_K_RATIO * self.epochs)
        for p in model.params[5:8]:
            p.requires_grad = False

        best_val_loss = float("inf")
        best_params = model.get_params()
        best_state = copy.deepcopy(model.state_dict())

        warmup_until = max(1, int(self.WARMUP_RATIO * self.epochs))
        base_lr = self.lr
        no_improve = 0

        print(f"\n[起点 {start_idx + 1}] 开始训练")
        print(f"[起点 {start_idx + 1}] 前{freeze_until}轮冻结拐点，仅优化斜率")

        for epoch in range(self.epochs):
            model.train()

            # 学习率 warmup
            if epoch < warmup_until:
                cur_lr = base_lr * (epoch + 1) / warmup_until
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr

            # 第二阶段解冻拐点
            if epoch == freeze_until:
                for p in model.params[5:8]:
                    p.requires_grad = True
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * 0.3
                print(f"[起点 {start_idx + 1}] epoch={epoch}: 解冻 k1/k2/k3")

            optimizer.zero_grad(set_to_none=True)

            reg_value = self.reg
            if epoch / self.epochs > 0.3:
                decay = 1.0 - 0.9 * min(
                    1.0, max(0.0, (epoch / self.epochs - 0.3) * 1.43)
                )
                reg_value = self.reg * decay

            loss, mse, order_loss, slope_order_loss = self._loss(
                model, X, Y, reg_value
            )
            loss.backward()

            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step(loss.item())

            if epoch % self.EVAL_EVERY == 0 or epoch == self.epochs - 1:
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
                    improved = "*"
                else:
                    no_improve += 1
                    improved = ""

                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"[起点 {start_idx + 1}] "
                    f"epoch={epoch:5d}/{self.epochs} | "
                    f"loss={loss.item():.8e} | "
                    f"mse={mse.item():.8e} | "
                    f"slope_order={slope_order_loss.item():.8e} | "
                    f"val_mse={val_loss:.8e} | "
                    f"best={best_val_loss:.8e} | "
                    f"lr={lr_now:.3e} {improved}"
                )

                if no_improve >= self.PATIENCE:
                    print(
                        f"[起点 {start_idx + 1}] 验证集连续"
                        f"{self.PATIENCE}次未改善，提前停止。"
                    )
                    break

        # 恢复验证集最优参数，再进行 LBFGS 精调
        model.load_state_dict(best_state)
        print(f"[起点 {start_idx + 1}] AdamW结束，进入LBFGS精调")

        try:
            lbfgs_params = [
                p for p in model.parameters() if p.requires_grad
            ]
            lbfgs = optim.LBFGS(
                lbfgs_params,
                lr=0.1,
                max_iter=self.LBFGS_STEPS,
                line_search_fn="strong_wolfe"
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

            print(f"[起点 {start_idx + 1}] LBFGS验证损失={val_loss:.8e}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_params = model.get_params()
                best_state = copy.deepcopy(model.state_dict())

        except Exception as exc:
            print(f"[起点 {start_idx + 1}] LBFGS精调失败，保留AdamW结果：{exc}")

        model.load_state_dict(best_state)
        evaluation = self.evaluate_model(model, self.X, self.y)

        print(
            f"[起点 {start_idx + 1}] 完成 | "
            f"val_loss={best_val_loss:.8e} | "
            f"R2={evaluation['R2']:.6f} | "
            f"MAE={evaluation['MAE']:.6f} N | "
            f"RMSE={evaluation['RMSE']:.6f} N"
        )

        return best_params, best_val_loss, evaluation

    def run(self):
        rng = np.random.default_rng(RANDOM_SEED)

        # 默认按完整加载片段划分，避免相邻采样点跨训练/验证集泄漏。
        train_idx, val_idx, split_info = split_train_validation(
            self.y,
            self.VAL_RATIO,
            rng,
            self.split_mode,
        )

        X_train = self.X[train_idx]
        y_train = self.y[train_idx]
        X_val = self.X[val_idx]
        y_val = self.y[val_idx]

        print("\n" + "=" * 72)
        print("[步骤 3] 数据集划分")
        print("=" * 72)
        print(f"训练集：{len(train_idx)} 条")
        print(f"验证集：{len(val_idx)} 条")
        if split_info["mode"] == "group":
            print(
                f"分组划分：{split_info['n_groups']} 个连续加载片段，"
                f"其中 {split_info['n_val_groups']} 个完整片段用于验证"
            )
        else:
            print("分组划分：随机逐样本划分")
        print(f"设备：{DEVICE}")

        X_t = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
        Y_t = torch.tensor(y_train, dtype=torch.float32, device=DEVICE).unsqueeze(1)
        X_v = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
        Y_v = torch.tensor(y_val, dtype=torch.float32, device=DEVICE).unsqueeze(1)

        # 按训练集力值分布构建50-bin逆频率权重
        hist_y, bin_edges_y = np.histogram(y_train, bins=50)
        bin_idx = np.clip(np.digitize(y_train, bin_edges_y) - 1, 0, 49)
        w_y = 1.0 / (hist_y[bin_idx] + 1.0)
        w_y = w_y * len(w_y) / w_y.sum()
        self.weights = torch.tensor(
            w_y, dtype=torch.float32, device=DEVICE
        )

        print(f"训练集力值分布：min={y_train.min():.6f}, max={y_train.max():.6f}")
        print(f"50-bin中空bin数量：{int((hist_y == 0).sum())}")
        if (hist_y == 0).sum() > 10:
            print("[警告] 训练数据力值分布稀疏，可能影响参数辨识。")

        global_best = None

        print("\n" + "=" * 72)
        print(f"[步骤 4] 开始多起点优化：{self.n_starts} 个起点")
        print("=" * 72)

        for start_idx in range(self.n_starts):
            init = self.init_params.copy()

            if start_idx > 0:
                # 原程序扰动方式：拐点±300 ADC，斜率乘以0.7~1.3
                n_ch = init.shape[0]
                init[:, 5:8] += rng.uniform(-300, 300, size=(n_ch, 3))
                init[:, 1:5] *= rng.uniform(0.7, 1.3, size=(n_ch, 4))
                init[:, 5:8] = np.clip(init[:, 5:8], 0, ADC_MAX_VALUE)

                # 排序并尝试维持最小间隔
                for ch in range(n_ch):
                    kk = np.sort(init[ch, 5:8])
                    if kk[1] - kk[0] < self.MIN_K_GAP:
                        kk[1] = kk[0] + self.MIN_K_GAP
                    if kk[2] - kk[1] < self.MIN_K_GAP:
                        kk[2] = kk[1] + self.MIN_K_GAP
                    init[ch, 5:8] = np.clip(kk, 0, ADC_MAX_VALUE)

            init[:, 0] = 0.0

            print("\n" + "-" * 72)
            print(
                f"[多起点] 起点 {start_idx + 1}/{self.n_starts} "
                f"| 初始斜率范围={init[:, 1:5].min():.6g}~{init[:, 1:5].max():.6g} "
                f"| 初始拐点范围={init[:, 5:8].min():.2f}~{init[:, 5:8].max():.2f}"
            )

            params, val_loss, evaluation = self._train_one(
                X_t, Y_t, X_v, Y_v, init, start_idx
            )

            if global_best is None or val_loss < global_best["val_loss"]:
                global_best = {
                    "params": params,
                    "val_loss": val_loss,
                    "evaluation": evaluation,
                    "start_idx": start_idx,
                }
                print(
                    f"[多起点] 起点 {start_idx + 1} 刷新全局最优 "
                    f"| val_loss={val_loss:.8e} "
                    f"| R2={evaluation['R2']:.6f}"
                )

        if global_best is None:
            raise RuntimeError("所有起点均未产生有效结果。")

        print("\n" + "=" * 72)
        print("[步骤 5] 多起点优化完成")
        print("=" * 72)
        print(f"最终采用起点：{global_best['start_idx'] + 1}")
        print(f"最佳验证损失：{global_best['val_loss']:.10e}")

        return global_best


# ============================================================
# 5. 结果保存与诊断
# ============================================================

def save_results(result, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    params = np.asarray(result["params"], dtype=np.float64)
    params[:, 0] = 0.0
    params[:, 1:5] = np.maximum(params[:, 1:5], 0.0)
    params[:, 5:8] = np.clip(params[:, 5:8], 0.0, ADC_MAX_VALUE)

    param_columns = ["b", "s1", "s2", "s3", "s4", "k1", "k2", "k3"]
    param_path = os.path.join(output_dir, "optimized_params_192x8.csv")
    pd.DataFrame(params, columns=param_columns).to_csv(
        param_path, index=False, encoding="utf-8-sig"
    )

    evaluation = result["evaluation"]
    pred_path = os.path.join(output_dir, "training_predictions.csv")
    pd.DataFrame({
        "true_force_N": evaluation["true_values"],
        "pred_force_N": evaluation["predictions"],
        "error_N": evaluation["predictions"] - evaluation["true_values"],
        "abs_error_N": np.abs(
            evaluation["predictions"] - evaluation["true_values"]
        )
    }).to_csv(pred_path, index=False, encoding="utf-8-sig")

    gaps = np.diff(params[:, 5:8], axis=1)
    slope_diffs = np.diff(params[:, 1:5], axis=1)
    slope_violations = np.maximum(-slope_diffs, 0.0)

    metrics = {
        "best_start": int(result["start_idx"] + 1),
        "best_validation_loss": float(result["val_loss"]),
        "R2": evaluation["R2"],
        "MAE_N": evaluation["MAE"],
        "RMSE_N": evaluation["RMSE"],
        "MAPE_percent": evaluation["MAPE"],
        "MaxError_N": evaluation["MaxError"],
        "min_channel_force_N": evaluation["min_channel_force"],
        "min_k_gap": float(gaps.min()),
        "slope_min": float(params[:, 1:5].min()),
        "slope_max": float(params[:, 1:5].max()),
        "slope_order_violation_count": int(
            np.count_nonzero(slope_violations > 1e-6)
        ),
        "max_slope_order_violation": float(slope_violations.max()),
    }

    metrics_path = os.path.join(output_dir, "optimization_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

    print("\n" + "=" * 72)
    print("[步骤 6] 最终模型诊断")
    print("=" * 72)
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\n输出文件：")
    print(f"优化参数：{param_path}")
    print(f"预测结果：{pred_path}")
    print(f"评价指标：{metrics_path}")


# ============================================================
# 6. 主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="192通道触觉传感器分段线性参数优化调试程序"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--reg", type=float, default=REGULARIZATION)
    parser.add_argument("--starts", type=int, default=N_STARTS)
    parser.add_argument(
        "--split-mode",
        choices=("group", "random"),
        default=SPLIT_MODE,
        help="group按完整加载片段分层划分，random保留逐样本随机划分",
    )
    parser.add_argument(
        "--slope-order-weight",
        type=float,
        default=SLOPE_ORDER_WEIGHT,
        help="ADC饱和斜率顺序软约束权重，设为0可关闭",
    )
    parser.add_argument("--q7", type=str, default=Q7_CSV_PATH)
    parser.add_argument("--data", type=str, default=TRAINING_CSV_PATH)
    parser.add_argument("--out", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    if (
        args.epochs <= 0
        or args.lr <= 0
        or args.reg < 0
        or args.starts <= 0
        or args.slope_order_weight < 0
    ):
        raise ValueError(
            "epochs、lr、starts必须大于0，reg和slope-order-weight不能小于0。"
        )

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("=" * 72)
    print("192通道分段线性标定模型 - 参数优化调试")
    print("=" * 72)
    print(f"Q7初始参数：{args.q7}")
    print(f"训练数据：  {args.data}")
    print(f"迭代次数：  {args.epochs}")
    print(f"学习率：    {args.lr}")
    print(f"正则系数：  {args.reg}")
    print(f"多起点数：  {args.starts}")
    print(f"数据划分：  {args.split_mode}")
    print(f"斜率饱和约束权重：{args.slope_order_weight}")
    print(f"运行设备：  {DEVICE}")
    print(f"输出目录：  {args.out}")

    start_time = time.time()

    init_params = load_q7_initial_params(args.q7)
    X, y = load_training_data(args.data)

    if X.shape[1] != init_params.shape[0]:
        raise ValueError(
            f"通道数量不匹配：训练数据有{X.shape[1]}通道，"
            f"Q7参数有{init_params.shape[0]}通道。"
        )

    worker = OptimWorker(
        X=X,
        y=y,
        init_params=init_params,
        epochs=args.epochs,
        lr=args.lr,
        reg=args.reg,
        n_starts=args.starts,
        split_mode=args.split_mode,
        slope_order_weight=args.slope_order_weight,
    )

    result = worker.run()
    save_results(result, args.out)

    print(f"\n总耗时：{time.time() - start_time:.2f} 秒")
    print("优化程序运行结束。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序发生错误：")
        print(exc)
        traceback.print_exc()
        input("\n按回车键退出...")
