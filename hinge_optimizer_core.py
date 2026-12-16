"""通用分段 hinge 参数优化引擎。

模型（每个 ADC 通道独立一套参数，192 个通道共享同一套训练流程）：
    xp    = relu(x)                                # 输入 ADC 先取正
    y_raw = s1*xp + Σ_{i=2..S} (s_i - s_{i-1}) * relu(xp - k_{i-1})
    y     = max(y_raw, 0)                          # 每通道力值
    force = Σ_{channel=1..192} y_channel           # 预测总力值（N）

输入参数矩阵格式（每行一个通道，列顺序固定）：
    [b, s1...sS, k1...k(S-1)]
    b    : 截距，本引擎强制为 0（不参与训练，见 load_initial_params）
    s_i  : 第 i 段斜率（必须 > 0，经 softplus 保证）
    k_i  : 第 i 个拐点（ADC 值，0~4095，经 sigmoid 保证，严格递增）

参数文件列数决定分段数：
    columns = 2 * S        # 例如 20 列 -> S=10 段（initial_params_192x20.csv）

整体流程：
    load_initial_params() → load_training_data() → split_train_validation()
    → 多起点 VariableSegmentHinge 训练（AdamW + LBFGS）
    → save_and_report() 写出参数/预测/检查点/指标

输出目录固定写 4 个文件（见 save_and_report）：
    optimized_params_192x{2S}.csv、training_predictions.csv、
    model_checkpoint.pt、metrics.json
matplotlib 可用时额外生成 error_scatter.png（左：误差-真实值+中位数/P5~P95；
右：预测值-真实值，y=x 为理想线）。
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


# ============================================================================
# 全局常量：训练超参 + 数据/模型约束（改这里即可全局生效）
# ============================================================================
NUM_CHANNELS = 192            # 传感器通道数 = 12 行 × 16 列，参数矩阵固定 192 行
ADC_MAX_VALUE = 4095.0        # ADC 满量程；拐点 sigmoid 上限与裁剪范围
EPOCHS = 5000                 # 每个起点的最大迭代轮数
LEARNING_RATE = 0.03          # AdamW 基础学习率（warmup 从 0 线性升到这里）
REGULARIZATION = 1e-6         # 参数向初始值回拉的 L2 权重（训练 30% 后逐步衰减到 0.1×）
N_STARTS = 10                 # 多起点次数，取验证集 loss 最小的起点
WARMUP_RATIO = 0.1            # 前 10% epoch 做学习率 warmup
FREEZE_K_RATIO = 0.3          # 前 30% epoch 冻结拐点，只先学斜率
EVAL_EVERY = 100              # 每 100 个 epoch 在验证集上评估一次
LBFGS_STEPS = 60              # AdamW 收敛后 LBFGS 精调的最大迭代步数
VAL_RATIO = 0.2               # 验证集占比 20%
PATIENCE = 10                 # 连续 10 次评估无提升则早停（评估间隔 100 epoch）
MIN_K_GAP = 25                # 相邻拐点最小间隔（ADC），软约束 + 多起点扰动时强制
RANDOM_SEED = 42              # 全局随机种子，保证划分/初始化可复现
GROUP_LOW_FORCE_THRESHOLD = 0.15   # 力值 ≤0.15 N 视为“空载”，用它切分加载片段
GROUP_MIN_REST_SAMPLES = 3         # 空载段至少连续 3 个样本才作为片段分隔
# 空间监督网格：192 通道按 16 行 × 12 列排列，通道编号 row-major
# 顺序与界面 config.SENSOR_ROWS / SENSOR_COLS、基线 reshape 完全一致
SPATIAL_ROWS = 16
SPATIAL_COLS = 12
FULL_SCALE_RATIO = 2.0             # 全 4095 虚拟输入总力上限 = 该系数 × y_max
# 有 CUDA 就用 GPU；注意 GPU 训练结果与 CPU 可能有极小的浮点差异
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# 手动配置：修改分段数后，只需修改 DEFAULT_INITIAL_PARAMS_CSV
# 例如 8段 -> initial_params_192x16.csv
#      10段 -> initial_params_192x20.csv
# 列数 = 2×分段数；文件行列含义见文件头 docstring。
# 命令行 --init-params / --data / --out 可临时覆盖这两个默认值。
# ============================================================================
DEFAULT_INITIAL_PARAMS_CSV = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\initial_params_192x8.csv" 
)
DEFAULT_TRAINING_DATA_CSV = (
    #r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\training_data.csv"
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\dataset\s1\calibration\training_all.csv"
)

# 数据读取：参数矩阵与训练 CSV 的读取/校验
def parameter_columns(num_segments):
    """返回参数矩阵的列名，顺序与模型完全一致：[b, s1..sS, k1..k(S-1)]。

    例：num_segments=10 → ["b", "s1".."s10", "k1".."k9"] 共 20 列。
    """
    return (
        ["b"]
        + [f"s{i}" for i in range(1, num_segments + 1)]
        + [f"k{i}" for i in range(1, num_segments)]
    )


def read_csv_auto_encoding(path, **kwargs):
    """按 utf-8-sig → gbk → utf-8 依次尝试读取 CSV。

    现场数据常见是 Excel 导出的 GBK/BOM 混合编码，这样能避免手动转码。
    全部失败时把每种编码的错误信息拼起来抛出，方便定位。
    """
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
    """读取并校验初始参数矩阵，返回 (params[192, 2S], num_segments)。

    校验规则（对应下一阶段可继续优化的前提）：
      * 必须 192 行；列数必须是偶数且 = 2×分段数；
      * 无 NaN/Inf；斜率全部 > 0；拐点严格递增；
      * 截距列 b 强制归零（模型里 b 不参与训练）。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"找不到初始参数矩阵：{path}\n"
            "请先运行 Q7_to_initial_params_192.m。"
        )
    df = read_csv_auto_encoding(path)
    # errors="coerce" 让空字符串/异常值变 NaN，随后统一由 isfinite 检查拦下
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
    # 第 1..S 列是斜率 s_i，必须严格大于 0
    if np.any(params[:, 1:1 + num_segments] <= 0):
        raise ValueError("所有分段斜率必须大于0。")
    # 第 S+1..2S-1 列是拐点 k_i，必须严格递增（否则 hinge 分段顺序错乱）
    if np.any(np.diff(params[:, 1 + num_segments:], axis=1) <= 0):
        raise ValueError("所有拐点必须严格递增。")

    params[:, 0] = 0.0      # 截距 b 固定为 0
    return params.copy(), num_segments


def load_training_data(path):
    """读取训练 CSV，返回 (X[有效样本,192], y[有效样本], source_rows[有效样本])。

    约定：第 1 列是力值标签 y(N)，紧跟的 192 列是 adc_000..adc_191。
    多余列忽略；y 或任一 ADC 非有限值的行整行丢弃。
    source_rows 是“该样本在 CSV 中的 1-based 行号（含表头）”，
    方便把预测误差直接定位回 Excel 行（见 save_and_report 的 CSV行 输出）。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到训练数据：{path}")
    df = read_csv_auto_encoding(path)
    split_columns = [str(column).strip() for column in df.columns]

    # 防止误把 training_predictions.csv 当训练数据喂进来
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
    # 一行里只要 y 或任一通道是 NaN/Inf，就丢弃该行
    valid_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    # +2：pandas 0-based 行号 → CSV 1-based 行号，再 +1 跳过表头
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


def spatial_grid_smoothness(values):
    """按 16×12 网格计算四邻域平方差均值（空间平滑损失的基础算子）。

    参数 ``values`` 最后一维必须正好是 192 个通道，其余维可以是任意批量/
    参数列。例：
      * values.shape = (N, 192)  → 每样本通道力图的平滑度；
      * values.shape = (S, 192)  → 每段参数的平滑度（调用方先转置）。
    返回横向、纵向相邻通道差平方的均值（两者再平均），越小说明相邻
    通道越接近，越大说明空间变化越剧烈。
    """
    if values.shape[-1] != SPATIAL_ROWS * SPATIAL_COLS:
        raise ValueError(
            f"空间网格需要 {SPATIAL_ROWS * SPATIAL_COLS} 个通道，"
            f"实际最后一维为 {values.shape[-1]}。"
        )
    grid = values.reshape(
        *values.shape[:-1], SPATIAL_ROWS, SPATIAL_COLS
    )
    horizontal = (
        grid[..., :, 1:] - grid[..., :, :-1]
    ).pow(2).mean()
    vertical = (
        grid[..., 1:, :] - grid[..., :-1, :]
    ).pow(2).mean()
    return 0.5 * (horizontal + vertical)


# 加载片段划分
def build_loading_groups(y):
    """按“空载间隔”把采集序列切分成一次次独立的加载过程（组）。

    规则：y ≤ GROUP_LOW_FORCE_THRESHOLD(0.15 N) 的连续段视为空载；
    只有连续空载样本数 ≥ GROUP_MIN_REST_SAMPLES(3) 时才作为组分隔，
    过短的空载（抖动）不断开，避免把一次加载切成碎片。
    返回：np.int64 索引数组的列表，每组是一次加载过程的样本下标。
    """
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    low_force = y <= GROUP_LOW_FORCE_THRESHOLD
    # diff 后：+1 = 空载开始，-1 = 空载结束；首尾补 False 便于提取边界
    transitions = np.diff(np.r_[False, low_force, False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)

    # 以“合格空载段的起点”作为组的分割点，首尾各补 0 和 n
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
    """划分训练/验证集，返回 (train_idx, val_idx, split_info)。

    split_mode="random"：全样本打乱后取 20% 做验证集，简单但同一次
        加载过程的相邻帧可能同时出现在训练和验证中，指标偏乐观。
    split_mode="group" ：先 build_loading_groups() 得到整组加载过程，
        再以整组为单位选验证集（默认约 20% 的组）。同时按力值
        [<1, 1~5, 5~15, ≥15 N] 四个区间做分层，随机尝试若干次，
        选择“各区间样本比例最接近总体 + 验证集大小接近 20%”的一组，
        避免验证集只覆盖小载荷段。至少需要 2 个加载组。
    """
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

    # 力值分箱：digitize 返回 0..3，分别对应 [0,1)、[1,5)、[5,15)、[15,+inf)
    force_bins = np.digitize(y, [1.0, 5.0, 15.0])
    total_bin_counts = np.bincount(force_bins, minlength=4)
    group_bin_counts = np.zeros((len(groups), 4), dtype=np.int64)
    group_sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
    for i, group in enumerate(groups):
        group_bin_counts[i] = np.bincount(
            force_bins[group], minlength=4
        )

    # 目标：验证集各区间样本数 ≈ val_ratio × 总体各区间样本数
    target_bin_counts = float(val_ratio) * total_bin_counts
    target_size = float(val_ratio) * n_samples
    # 验证集组数在目标附近 [-2, +3] 的窗口内搜索
    target_group_count = max(1, int(round(float(val_ratio) * len(groups))))
    min_groups = max(1, target_group_count - 2)
    max_groups = min(len(groups) - 1, target_group_count + 3)

    selection_seed = int(rng.integers(0, np.iinfo(np.uint32).max))
    selection_rng = np.random.default_rng(selection_seed)
    # 组越多尝试次数越多，但限制在 300~1500 次，避免耗时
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
            # 评分 = 分箱比例误差 + 总量误差 + 2×稀有区间缺失惩罚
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

    # 选中的组整体进验证集，其余进训练集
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
    """可训练的分段线性 hinge 模型（192 通道各一套参数）。

    参数存储方式（关键设计）：
      * 直接优化 s_i、k_i 会被“斜率必须>0、拐点必须递增”卡死，
        所以内部保存无约束变量 u，再经 softplus/sigmoid 变到有约束空间：
            s_i = softplus(u_i) + 1e-6          # 恒正
            k_i = ADC_MAX_VALUE * sigmoid(u_i)  # 0~4095
      * b（params[0]）不训练，恒为 0。
      * anchor 是初始参数（全部通道），用于 reg_loss 把参数拉回初值。
      * slope_cap 可选（D 阶段有界斜率）：给出后斜率不再是 softplus，
        而是 ``1e-6 + (slope_cap-1e-6)*sigmoid(u)``，即每段斜率严格落在
        (0, slope_cap) 内，避免最后一段斜率无限增大导致外推爆炸。
    """

    def __init__(self, init_params, anchor_params=None, slope_cap=None):
        super().__init__()
        init = np.asarray(init_params, dtype=np.float32).copy()
        if init.ndim != 2 or init.shape[1] % 2 != 0:
            raise ValueError(f"参数矩阵形状无效：{init.shape}")

        self.num_segments = init.shape[1] // 2
        self.num_params = init.shape[1]
        if anchor_params is None:
            anchor_params = init
        anchor = np.asarray(anchor_params, dtype=np.float32).copy()
        if anchor.shape != init.shape:
            raise ValueError("正则锚点与初始参数形状不一致。")

        # 把有约束的初始参数反变换成无约束变量，作为可训练参数的初值
        unconstrained = np.empty(init.shape, dtype=np.float64)
        eps = 1e-6
        slope_end = 1 + self.num_segments
        self.bounded_slope = slope_cap is not None
        if self.bounded_slope:
            cap = float(slope_cap)
            if cap <= 2.0 * eps:
                raise ValueError(
                    f"有界斜率上限必须大于{2.0 * eps}，当前为{cap}。"
                )
            # 上限作为 buffer 随模型移动设备；斜率参数化使用它
            self.register_buffer(
                "slope_cap", torch.tensor(cap, dtype=torch.float32)
            )
            span = cap - eps
            # 初值/锚点中超过上限的斜率裁剪到 cap-eps，否则反变换不可达；
            # 这样 reg_loss 的目标也一定是参数化能到达的点。
            for matrix in (init, anchor):
                matrix[:, 1:slope_end] = np.clip(
                    matrix[:, 1:slope_end],
                    eps,
                    eps + span * (1.0 - 1e-6),
                )
            for i in range(1, slope_end):
                probability = (
                    init[:, i].astype(np.float64) - eps
                ) / span
                probability = np.clip(
                    probability, eps, 1.0 - eps
                )
                # sigmoid 的反函数（logit）
                unconstrained[:, i] = np.log(
                    probability / (1.0 - probability)
                )
        else:
            for i in range(1, slope_end):
                value = np.clip(init[:, i], eps, None)
                # softplus 的反函数：u = x + log(1 - exp(-x))，保证 softplus(u)=x
                unconstrained[:, i] = value + np.log(-np.expm1(-value))
        for i in range(slope_end, self.num_params):
            probability = np.clip(
                init[:, i] / ADC_MAX_VALUE,
                eps,
                1.0 - eps,
            )
            # sigmoid 的反函数（logit）：u = log(p/(1-p))
            unconstrained[:, i] = np.log(
                probability / (1.0 - probability)
            )
        unconstrained[:, 0] = 0.0

        # anchor 作为 buffer 随模型移动设备，但不参与梯度
        self.register_buffer(
            "anchor", torch.tensor(anchor, dtype=torch.float32)
        )
        # 每个参数列一个独立 Parameter，便于分阶段冻结拐点
        self.params = nn.ParameterList([
            nn.Parameter(
                torch.tensor(unconstrained[:, i], dtype=torch.float32)
            )
            for i in range(self.num_params)
        ])
        self.params[0].requires_grad = False    # 截距 b 固定为 0

    def constrained(self):
        """把无约束参数变换到实际物理空间，返回 (slopes, knots) 两个列表。

        slopes[i] : 第 i+1 段斜率（softplus 后恒正）
        knots[i]  : 第 i+1 个拐点 ADC 值（sigmoid 后在 0~4095）
        """
        slope_end = 1 + self.num_segments
        if self.bounded_slope:
            # 有界斜率：1e-6 + (cap-1e-6)*sigmoid(u)，严格在 (0, cap) 内
            slopes = [
                1e-6 + (self.slope_cap - 1e-6) * torch.sigmoid(
                    self.params[i]
                )
                for i in range(1, slope_end)
            ]
        else:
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
        """输入 (N,192) ADC，输出 (N,192) 每通道力值（已 clamp≥0）。

        分段线性等价写法：总斜率在第 i 段 = s_i，在拐点 k_i 处增加
        (s_{i+1} - s_i) 的斜率增量。
        """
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
        """导出当前有约束参数矩阵 (192, 2S)，numpy 格式，b 列为 0。"""
        with torch.no_grad():
            slopes, knots = self.constrained()
            zeros = torch.zeros_like(slopes[0])
            return torch.stack(
                [zeros, *slopes, *knots], dim=1
            ).cpu().numpy()

    def reg_loss(self, weight):
        """参数正则：slopes/knots 与初始 anchor 的逐列 MSE 之和 × weight。

        目的是防止训练把参数推得太远离初始标定值（过拟合小批量数据）。
        """
        slopes, knots = self.constrained()
        current = torch.stack([*slopes, *knots], dim=1)
        target = self.anchor[:, 1:]
        return weight * sum(
            torch.mean((current[:, i] - target[:, i]) ** 2)
            for i in range(current.shape[1])
        )

# 损失函数
class GenericOptimizer:
    """一次完整优化任务的封装：划分数据 → 多起点训练 → 返回全局最优结果。

    与具体阶段无关；B/C/D 阶段的差异通过构造参数传入（划分方式、MSE 形式、
    拐点/斜率顺序惩罚权重），见各 *_model.py 入口。
    """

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
        patience=PATIENCE,
        anchor_per_start=False,
        legacy_validation=False,
        spatial_param_weight=0.0,
        spatial_force_weight=0.0,
        concavity_weight=0.0,
        last_knot_weight=0.0,
        full_scale_weight=0.0,
        full_scale_ratio=FULL_SCALE_RATIO,
        slope_cap_factor=None,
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
        # 以下开关仅 A_model（复原 optimize_calibration.py）使用，默认值保持 B/C/D 行为不变
        self.patience = int(patience)              # 连续几次评估无提升则早停
        self.anchor_per_start = bool(anchor_per_start)  # 正则锚点=该起点初值（旧程序）
        self.legacy_validation = bool(legacy_validation)  # 旧程序验证集 loss 计算方式
        # 以下开关仅 D_model（空间监督方案）使用，默认 0/None = 完全关闭，
        # 因此 A/B/C 的训练过程和结果不会受影响。
        self.spatial_param_weight = float(spatial_param_weight)
        self.spatial_force_weight = float(spatial_force_weight)
        self.concavity_weight = float(concavity_weight)
        self.last_knot_weight = float(last_knot_weight)
        self.full_scale_weight = float(full_scale_weight)
        self.full_scale_ratio = float(full_scale_ratio)
        self.slope_cap_factor = (
            None if slope_cap_factor is None else float(slope_cap_factor)
        )
        if self.slope_cap_factor is not None and self.slope_cap_factor <= 0:
            self.slope_cap_factor = None
        # 以下三项在 run() 里根据训练数据填充
        self.weights = None      # 按力值直方图给样本加权，平衡各载荷段
        self.train_idx = None    # 训练集下标
        self.val_idx = None      # 验证集下标
        self.x_support = None    # 每通道训练集 ADC 最大值（末拐点支撑约束用）
        self.y_max = None        # 训练数据最大力值（有界斜率/虚拟输入约束用）
        self.slope_cap = None    # 有界斜率上限（N/ADC），run() 中计算

    @staticmethod
    def evaluate_model(model, X, y, source_rows):
        """对给定样本集评估模型，返回 R2/MAE/RMSE/MaxError 及逐样本明细。"""
        model.eval()
        with torch.no_grad():
            x_tensor = torch.as_tensor(
                X, dtype=torch.float32, device=DEVICE
            )
            # 192 通道输出求和 = 该样本的总力值预测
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

    def _loss(self, model, X, Y, reg_value, spatial_scale=1.0):
        """总损失 = 加权 MSE + 拐点顺序 + 斜率顺序 + 参数正则 + D 空间项。

        MSE 权重：1/(y+1) 降低大载荷的绝对误差影响，再乘样本直方图权重。
        mse_mode="legacy"/"pointwise" 数学等价，只是张量形状不同（历史代码）。

        以下五项仅当对应权重 >0 时计算（D_model 启用，默认全部为 0）：
          * spatial_param  : 相邻通道参数改动量（相对初值）的空间平滑；
          * spatial_force  : 每样本归一化通道力图的四邻域空间平滑；
          * concavity      : 相邻段斜率增加惩罚（鼓励斜率不增/凹形饱和）；
          * last_knot      : 最后拐点超出该通道数据 ADC 最大值的惩罚；
          * full_scale     : 全 4095 虚拟输入的总力上限惩罚（可选兜底）。
        这些新项统一乘以 spatial_scale（训练 30%~50% epoch 线性 ramp 到 1），
        避免一开始就压制纯数据拟合；返回 (loss, 各分量字典)。
        """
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
        # 拐点顺序软约束：相邻拐点距离不足 MIN_K_GAP 时按差距惩罚
        knot_loss = torch.zeros((), device=DEVICE)
        if self.knot_order_weight > 0 and len(knots) > 1:
            knot_loss = self.knot_order_weight * sum(
                torch.relu(MIN_K_GAP - (knots[i + 1] - knots[i]))
                for i in range(len(knots) - 1)
            ).mean()

        # 斜率顺序软约束：s_i < s_{i+1} 时按相对差值惩罚（鼓励刚度单调不减）
        slope_loss = torch.zeros((), device=DEVICE)
        if self.slope_order_weight > 0 and len(slopes) > 1:
            slope_loss = self.slope_order_weight * sum(
                torch.relu(
                    (slopes[i] - slopes[i + 1])
                    / (slopes[i] + slopes[i + 1] + 1e-8)
                )
                for i in range(len(slopes) - 1)
            ).mean()

        # ---------------- D 阶段：空间监督 + 末段约束 ----------------
        # 所有新项默认权重 0，此时以下分支都不执行，A/B/C 的 loss 与原版一致
        spatial_param_loss = torch.zeros((), device=DEVICE)
        spatial_force_loss = torch.zeros((), device=DEVICE)
        concavity_loss = torch.zeros((), device=DEVICE)
        support_loss = torch.zeros((), device=DEVICE)
        full_scale_loss = torch.zeros((), device=DEVICE)

        if self.spatial_param_weight > 0 and len(slopes) > 0:
            # 斜率按初值归一化（分母设 1e-3 下限，避免初值接近 1e-6 时放大失控）
            current_slopes = torch.stack(slopes, dim=1)       # (192,S)
            anchor_slopes = model.anchor[:, 1:1 + len(slopes)]
            delta_slopes = (
                current_slopes - anchor_slopes
            ) / anchor_slopes.clamp_min(1e-3)
            param_smooth = spatial_grid_smoothness(delta_slopes.T)
            if len(knots) > 0:
                current_knots = torch.stack(knots, dim=1)
                start = 1 + len(slopes)
                anchor_knots = model.anchor[:, start:start + len(knots)]
                delta_knots = (
                    current_knots - anchor_knots
                ) / ADC_MAX_VALUE
                # 斜率、拐点两部分的平滑度取平均
                param_smooth = 0.5 * (
                    param_smooth
                    + spatial_grid_smoothness(delta_knots.T)
                )
            spatial_param_loss = (
                self.spatial_param_weight * spatial_scale * param_smooth
            )

        if self.spatial_force_weight > 0:
            # 每样本把通道力归一化成占比图 p，鼓励相邻通道占比接近；
            # p 量级约 1/有效通道数，乘 NUM_CHANNELS 后与 MSE 同量级可调
            total_force_map = ch_out.sum(dim=1, keepdim=True)
            force_share = ch_out / (total_force_map + 1e-8)
            force_smooth = spatial_grid_smoothness(force_share)
            spatial_force_loss = (
                self.spatial_force_weight
                * spatial_scale
                * NUM_CHANNELS
                * force_smooth
            )

        if self.concavity_weight > 0 and len(slopes) > 1:
            concavity_loss = self.concavity_weight * spatial_scale * sum(
                torch.relu(
                    (slopes[i + 1] - slopes[i])
                    / (slopes[i] + slopes[i + 1] + 1e-8)
                )
                for i in range(len(slopes) - 1)
            ).mean()

        if (
            self.last_knot_weight > 0
            and len(knots) > 0
            and self.x_support is not None
        ):
            # 只在训练集确实有响应的通道上约束，避免惩罚从未激活的通道；
            # 最后拐点超过该通道数据最大 ADC 的部分按满量程归一化
            active = self.x_support > MIN_K_GAP
            if bool(active.any()):
                excess = torch.relu(
                    knots[-1] - self.x_support
                ) / ADC_MAX_VALUE
                support_loss = (
                    self.last_knot_weight
                    * spatial_scale
                    * excess[active].mean()
                )

        if self.full_scale_weight > 0 and self.y_max is not None:
            # 可选兜底：所有通道都推到 4095 的虚拟输入，总力不应超过
            # full_scale_ratio * y_max；权重默认 0（关闭），避免扭曲正常拟合
            virtual = torch.full(
                (1, NUM_CHANNELS),
                ADC_MAX_VALUE,
                dtype=X.dtype,
                device=X.device,
            )
            virtual_total = model(virtual).sum()
            limit = max(self.y_max * self.full_scale_ratio, 1e-6)
            full_scale_loss = (
                self.full_scale_weight
                * spatial_scale
                * torch.relu(virtual_total / limit - 1.0).pow(2)
            )

        reg_loss = model.reg_loss(reg_value)
        loss = (
            mse
            + knot_loss
            + slope_loss
            + reg_loss
            + spatial_param_loss
            + spatial_force_loss
            + concavity_loss
            + support_loss
            + full_scale_loss
        )
        components = {
            "mse": mse,
            "knot": knot_loss,
            "slope": slope_loss,
            "reg": reg_loss,
            "spatial_param": spatial_param_loss,
            "spatial_force": spatial_force_loss,
            "concavity": concavity_loss,
            "knot_support": support_loss,
            "full_scale": full_scale_loss,
        }
        return loss, components

    def _validation_loss(self, model, X_val, Y_val):
        """验证集纯 MSE（不乘样本权重、不加正则），用于早停与选优。

        默认：val_pred(N,) 与 Y_val.squeeze(1)(N,) 的标准逐样本 MSE。
        legacy_validation=True 时复刻 optimize_calibration.py 的写法：
        val_pred 为 (N,)，Y_val 为 (N,1)，两者直接相减会广播成 (N,N)
        再取均值（旧程序的“验证集逻辑”，A_model 用此开关保持一致）。
        """
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val).sum(dim=1)
            if self.legacy_validation:
                return torch.mean((val_pred - Y_val) ** 2).item()
            return torch.mean((val_pred - Y_val.squeeze(1)) ** 2).item()

    def _train_one(self, X, Y, X_val, Y_val, init_params, start_idx):
        """单起点训练：AdamW 主训练 → 早停 → LBFGS 精调 → 返回最佳结果。

        阶段划分（与上面常量对应）：
          1. epoch < 10%：学习率 warmup，从 0 线性升到 lr；
          2. epoch < 30%：冻结拐点，只学斜率；
          3. epoch == 30%：解冻拐点，学习率降到 0.3×；
          4. 之后每 100 epoch 评估验证集，连续 self.patience 次不提升则早停；
          5. 用历史最优权重做 LBFGS 精调（最多 60 步），再取最优。
        返回 (best_params, best_val_loss, evaluation, best_state)。
        """
        # 单起点训练
        model = VariableSegmentHinge(
            init_params,
            # 旧 optimize_calibration.py 的正则锚定“该起点扰动后的初值”；
            # 默认仍锚定全局初始参数（仅影响第 2 个及之后的起点）
            anchor_params=None if self.anchor_per_start else self.init_params,
            # D 阶段有界斜率：给出 slope_cap 时每段斜率被参数化限制在 cap 内
            slope_cap=self.slope_cap,
        ).to(DEVICE)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(trainable, lr=self.lr, weight_decay=0.0)
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,       # 触发时学习率减半
            patience=20,
            threshold=1e-4,
            min_lr=1e-6,
        )

        # 前 FREEZE_K_RATIO(30%) 的 epoch 先冻结拐点
        freeze_until = int(FREEZE_K_RATIO * self.epochs)    # 30% × 5000 = 1500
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
                # 线性 warmup，避免一开始大步长破坏初值
                cur_lr = self.lr * (epoch + 1) / warmup_until
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr

            if epoch == freeze_until:
                # 解冻拐点，同时降低学习率防止跳变
                for parameter in model.params[1 + self.num_segments:]:
                    parameter.requires_grad = True
                for group in optimizer.param_groups:
                    group["lr"] = self.lr * 0.3

            optimizer.zero_grad(set_to_none=True)
            # 训练 30% 后让正则权重线性衰减到 0.1×，后期更依赖数据
            reg_value = self.reg
            if epoch / self.epochs > 0.3:
                decay = 1.0 - 0.9 * min(
                    1.0,
                    max(0.0, (epoch / self.epochs - 0.3) * 1.43),
                )
                reg_value = self.reg * decay

            # D 空间项在 30%~50% epoch 线性 ramp（拐点解冻后逐步加入），
            # 默认关闭时 _loss 中全部为 0，不影响 A/B/C
            spatial_progress = epoch / max(1, self.epochs)
            spatial_scale = min(
                1.0,
                max(0.0, (spatial_progress - FREEZE_K_RATIO)
                    / max(1e-9, 0.2)),
            )
            loss, parts = self._loss(
                model, X, Y, reg_value, spatial_scale=spatial_scale
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0) #梯度裁剪
            optimizer.step()
            scheduler.step(loss.item()) # 训练loss

            # 每 EVAL_EVERY(100) 个 epoch（以及最后一轮）评估一次验证集
            if epoch % EVAL_EVERY == 0 or epoch == self.epochs - 1:
                # 验证 loss 用纯 MSE，不乘样本权重，便于跨起点比较
                val_loss = self._validation_loss(model, X_val, Y_val)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = model.get_params()
                    best_state = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1

                extra = ""
                if any(weight > 0 for weight in (
                    self.spatial_param_weight,
                    self.spatial_force_weight,
                    self.concavity_weight,
                    self.last_knot_weight,
                    self.full_scale_weight,
                )):
                    extra = (
                        f" | spar={parts['spatial_param'].item():.4e}"
                        f" sforce={parts['spatial_force'].item():.4e}"
                        f" concav={parts['concavity'].item():.4e}"
                        f" ksup={parts['knot_support'].item():.4e}"
                        f" full={parts['full_scale'].item():.4e}"
                        f" ramp={spatial_scale:.2f}"
                    )
                print(
                    f"[起点 {start_idx + 1}] "
                    f"epoch={epoch:5d}/{self.epochs} | "
                    f"loss={loss.item():.8e} | "
                    f"mse={parts['mse'].item():.8e} | "
                    f"knot={parts['knot'].item():.8e} | "
                    f"slope={parts['slope'].item():.8e} | "
                    f"val_mse={val_loss:.8e}"
                    f"{extra}"
                )
                if no_improve >= self.patience:
                    break

        # 回到历史最优权重，再做 LBFGS 精调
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
                # 精调阶段用原始正则（不衰减），已有空间项保持开启（scale=1）
                loss, _ = self._loss(
                    model, X, Y, self.reg, spatial_scale=1.0
                )
                loss.backward()
                return loss

            lbfgs.step(closure)
            val_loss = self._validation_loss(model, X_val, Y_val)
            # 只有验证集确实变好才保留 LBFGS 结果，否则仍用 AdamW 最优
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
        """执行完整流程：划分 → 样本加权 → N_STARTS 次训练 → 返回全局最优。"""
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
        ).unsqueeze(1)      # (N,1)，与 legacy 分支的 pred 形状匹配
        X_v = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
        Y_v = torch.tensor(
            y_val, dtype=torch.float32, device=DEVICE
        ).unsqueeze(1)

        # 样本权重：按力值 50 个直方图区间，样本越少的区间权重越大（反频率）
        hist_y, bin_edges = np.histogram(y_train, bins=50)
        bin_idx = np.clip(np.digitize(y_train, bin_edges) - 1, 0, 49)
        weights = 1.0 / (hist_y[bin_idx] + 1.0)
        weights = weights * len(weights) / weights.sum()   # 归一化，均值=1
        self.weights = torch.tensor(
            weights, dtype=torch.float32, device=DEVICE
        )

        # ---------------- D 阶段约束所需的训练数据统计 ----------------
        # 末拐点支撑：每通道训练集最大 ADC（仅用训练集，避免验证集泄漏）
        self.x_support = torch.tensor(
            X_train.max(axis=0), dtype=torch.float32, device=DEVICE
        )
        self.y_max = float(np.max(self.y))
        if self.slope_cap_factor is not None:
            # 有界斜率上限：每通道每段斜率 ≤ factor × y_max / ADC满量程
            self.slope_cap = (
                self.slope_cap_factor * self.y_max / ADC_MAX_VALUE
            )
            n_over = int(np.sum(
                self.init_params[:, 1:1 + self.num_segments] > self.slope_cap
            ))
            print(
                f"[D有界斜率] 上限={self.slope_cap:.6g} N/ADC"
                f"（{self.slope_cap_factor:g}×y_max/{ADC_MAX_VALUE:g}），"
                f"初值有{n_over}个斜率超过上限，按上限裁剪后训练"
            )
        spatial_enabled = any(weight > 0 for weight in (
            self.spatial_param_weight,
            self.spatial_force_weight,
            self.concavity_weight,
            self.last_knot_weight,
            self.full_scale_weight,
        ))
        if spatial_enabled:
            print(
                "[D空间监督] "
                f"参数平滑={self.spatial_param_weight:g} | "
                f"力场平滑={self.spatial_force_weight:g} | "
                f"凹性={self.concavity_weight:g} | "
                f"末拐点支撑={self.last_knot_weight:g} | "
                f"全量程兜底={self.full_scale_weight:g} | "
                "新项在30%~50%epoch线性启用"
            )

        global_best = None
        slope_start = 1
        slope_end = 1 + self.num_segments
        knot_start = slope_end
        knot_end = self.init_params.shape[1]
        # 多起点
        for start_idx in range(self.n_starts):
            init = self.init_params.copy()
            if start_idx > 0:
                # 后续起点在初始参数上做扰动，跳出局部最优：
                # 拐点 ±300 ADC，斜率 ×[0.7, 1.3]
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
                # 扰动后重新排序并强制 MIN_K_GAP，保证拐点严格递增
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
            # 以验证集 MSE 为唯一选优标准（越小越好）
            if global_best is None or val_loss < global_best["val_loss"]:
                global_best = {
                    "params": params,
                    "val_loss": val_loss,
                    "evaluation": evaluation,
                    "start_idx": start_idx,
                    "model_state_dict": state,
                    "val_idx": self.val_idx,
                    # D 阶段有界斜率上限随结果返回，保存 checkpoint 时复用
                    "slope_cap": self.slope_cap,
                }
                print(
                    f"[多起点] 起点{start_idx + 1}刷新最佳，"
                    f"val_mse={val_loss:.8e}"
                )

        return global_best


def save_prediction_diagnostics(
    true_values,
    predictions,
    signed_errors,
    split_column,
    output_dir,
    profile_name,
):
    """保存双面板预测诊断图 error_scatter.png。

    左图：误差 (pred - true) 随真实力值的变化，并叠加分箱中位数
          与 P5~P95 分位带；正误差=预测偏大，负误差=预测偏小。
          若存在明显“带状/椭圆”滞后结构，可在该图直接看出。
    右图：预测值 vs 真实值散点，虚线 y=x 为理想线。

    训练集/验证集用不同颜色区分；只在 matplotlib 可用时生成，
    缺少 matplotlib 或绘图失败时仅打印警告，不影响其它产物。
    """
    try:
        import matplotlib
        matplotlib.use("Agg")       # 无界面环境也能出图
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001 - 绘图失败不能影响主流程
        print(f"[警告] 未生成误差散点图：matplotlib 不可用（{exc}）")
        return None

    true_values = np.asarray(true_values, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    errors = np.asarray(signed_errors, dtype=float)
    # 与旧版预测 CSV 兼容：split 列里非 train 的都当作验证/测试集
    valid_mask = np.asarray(split_column).astype(str) != "train"
    train_mask = ~valid_mask

    # Windows 自带中文字体，避免中文标题/坐标轴显示成方框
    rc = {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
    try:
        with matplotlib.rc_context(rc):
            figure, axes = plt.subplots(1, 2, figsize=(15, 6))

            # ---------- 左图：误差 vs 真实力值 ----------
            ax = axes[0]
            ax.scatter(
                true_values[train_mask], errors[train_mask],
                s=6, alpha=0.45, color="tab:blue",
                label=f"train (n={int(train_mask.sum())})",
            )
            # 验证集点稍微大一点，好区分
            if valid_mask.any():
                ax.scatter(
                    true_values[valid_mask], errors[valid_mask],
                    s=14, alpha=0.85, color="tab:orange",
                    label=f"valid (n={int(valid_mask.sum())})",
                )
            ax.axhline(
                0, color="black", lw=1.0, ls="--", label="zero error"
            )

            low = float(true_values.min())
            high = float(true_values.max())
            if high > low:
                centers, med, p5, p95 = [], [], [], []
                for lo, hi in zip(
                    np.linspace(low, high, 25)[:-1],
                    np.linspace(low, high, 25)[1:],
                ):
                    mask = (true_values >= lo) & (true_values < hi)
                    if mask.sum() < 5:
                        continue
                    centers.append((lo + hi) / 2)
                    med.append(np.median(errors[mask]))
                    p5.append(np.percentile(errors[mask], 5))
                    p95.append(np.percentile(errors[mask], 95))
                if centers:
                    ax.plot(centers, med, "r-", lw=1.8, label="median")
                    ax.fill_between(
                        centers, p5, p95,
                        color="red", alpha=0.08, label="P5~P95",
                    )

            ax.set_xlabel("真实力值 (N)")
            ax.set_ylabel("误差 = 预测 - 真实 (N)")
            ax.set_title(
                "误差 vs 真实力值\n"
                "正=预测偏大, 负=预测偏小；滞后会成'带状/椭圆'"
            )
            ax.legend(loc="upper right", fontsize=9)
            ax.grid(alpha=0.3)

            # ---------- 右图：预测值 vs 真实值 ----------
            ax = axes[1]
            ax.scatter(
                true_values[train_mask], predictions[train_mask],
                s=6, alpha=0.45, color="tab:blue", label="train",
            )
            if valid_mask.any():
                ax.scatter(
                    true_values[valid_mask], predictions[valid_mask],
                    s=14, alpha=0.85, color="tab:orange", label="valid",
                )
            limit = max(float(true_values.max()),
                        float(predictions.max()), 1e-9) * 1.05
            ax.plot(
                [0, limit], [0, limit],
                "k--", lw=1.0, label="y = x (perfect)",
            )
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("真实力值 (N)")
            ax.set_ylabel("预测力值 (N)")
            ax.set_title(f"{profile_name} 预测值 vs 真实值")
            ax.legend(loc="upper left", fontsize=9)
            ax.grid(alpha=0.3)

            figure.tight_layout()
            path = os.path.join(output_dir, "error_scatter.png")
            figure.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(figure)
    except Exception as exc:  # noqa: BLE001 - 绘图失败不能影响主流程
        print(f"[警告] 未生成误差散点图：{exc}")
        return None
    return path


def print_error_segments(true_values, signed_errors):
    """按真实力值区间打印分段误差统计（MAE/平均有符号误差/P95|e|）。"""
    true_values = np.asarray(true_values, dtype=float)
    errors = np.asarray(signed_errors, dtype=float)
    print("\n=== 分段误差统计 ===")
    segments = [(0.0, 0.5), (0.5, 1.0), (1.0, 5.0), (5.0, 15.0),
                (15.0, np.inf)]
    for lo, hi in segments:
        mask = (true_values >= lo) & (true_values < hi)
        if mask.sum() == 0:
            continue
        item = errors[mask]
        print(
            f"[{lo:>4}, {hi if np.isfinite(hi) else 'inf':>4}) N | "
            f"n={int(mask.sum()):5d} | "
            f"MAE={np.mean(np.abs(item)):7.4f} | "
            f"mean_signed={np.mean(item):+7.4f} | "
            f"P95|e|={np.percentile(np.abs(item), 95):7.4f}"
        )


def save_and_report(
    result,
    initial_params,
    num_segments,
    output_dir,
    profile_name,
):
    """把最优结果落盘并在终端打印误差汇总。

    输出（均写入 output_dir）：
      optimized_params_192x{2S}.csv : 可直接作为下一阶段初始参数
      training_predictions.csv      : 逐样本 true/pred/error，split 标 train/validation
      model_checkpoint.pt           : 含 profile、段数、初始/优化参数、state_dict
      metrics.json                  : profile、段数、最佳起点、最佳验证 MSE
      error_scatter.png             : 双面板诊断图（误差-真实值 + 预测-真实值，matplotlib 可用时）
    注意：写出前会修正 b=0、斜率下限 1e-6、拐点裁剪到 [0,4095]；
    若某通道拐点失序（数值误差导致），排序后输出并告警。
    """
    os.makedirs(output_dir, exist_ok=True)
    columns = parameter_columns(num_segments)
    params = np.asarray(result["params"], dtype=np.float32)
    params[:, 0] = 0.0      # 再次确保截距为 0
    slope_start = 1
    knot_start = 1 + num_segments
    params[:, slope_start:knot_start] = np.maximum(
        params[:, slope_start:knot_start], 1e-6
    )
    params[:, knot_start:] = np.clip(
        params[:, knot_start:], 0.0, ADC_MAX_VALUE
    )

    # 修正浮点误差导致的拐点失序，保证输出文件能被 load_initial_params 再次读取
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
    # 先全部标 train，再把验证集下标改成 validation
    # dtype 用 object，避免 numpy 定长字符串把 "validation" 截成 "valid"
    split_column = np.full(len(all_eval["true_values"]), "train", dtype=object)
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

    # 双面板诊断图：左=误差随真实值分布（含中位数/P5~P95），右=pred vs true
    scatter_path = save_prediction_diagnostics(
        all_eval["true_values"],
        all_eval["predictions"],
        all_eval["signed_errors"],
        split_column,
        output_dir,
        profile_name,
    )

    # 检查点里同时存初始参数和优化后参数，便于任意环境复现/继续训练
    saved_model = VariableSegmentHinge(
        params,
        anchor_params=initial_params,
        # D 有界斜率结果需要按同样的参数化保存 state_dict
        slope_cap=result.get("slope_cap"),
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
        "slope_cap": result.get("slope_cap"),
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in saved_model.state_dict().items()
        },
    }, checkpoint_path)

    metrics_path = os.path.join(output_dir, "metrics.json")
    metrics_payload = {
        "profile": profile_name,
        "num_segments": num_segments,
        "best_start": int(result["start_idx"] + 1),
        "best_validation_mse": float(result["val_loss"]),
    }
    if result.get("slope_cap") is not None:
        metrics_payload["slope_cap"] = float(result["slope_cap"])
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, ensure_ascii=False, indent=2)

    def print_summary(name, item):
        """按“名称: R2 | MAE | RMSE | MaxError”格式打印一组指标。"""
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
    print_error_segments(all_eval["true_values"], all_eval["signed_errors"])

    # 打印绝对误差最大的 10 个样本，CSV行 可直接在原始数据里定位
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
    if scatter_path:
        print(f"预测诊断图：{scatter_path}")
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
    default_starts=None,
    patience=None,
    anchor_per_start=False,
    legacy_validation=False,
    spatial_param_weight=0.0,
    spatial_force_weight=0.0,
    concavity_weight=0.0,
    last_knot_weight=0.0,
    full_scale_weight=0.0,
    full_scale_ratio=FULL_SCALE_RATIO,
    slope_cap_factor=None,
):
    """B/C/D/A 入口统一的启动函数：解析命令行 → 读数据 → 训练 → 落盘。

    阶段差异全部由调用方（*_model.py）传入：
      default_split_mode : "random" 或 "group"
      mse_mode           : "legacy" 或 "pointwise"（数学等价）
      knot_order_weight  : 拐点顺序惩罚权重
      slope_order_weight : 斜率单调惩罚权重
      default_starts     : --starts 的默认值（None 时用全局 N_STARTS）
      patience           : 早停容忍次数（None 时用全局 PATIENCE；A_model 传 5 复刻旧程序）
      anchor_per_start   : 正则锚点是否取当前起点初值（旧程序为 True，默认 False）
      legacy_validation  : 验证集 loss 是否按旧程序广播写法计算（默认 False）
      ---- 以下仅 D_model（空间监督方案）使用，默认 0/None 关闭 ----
      spatial_param_weight : 相邻通道参数改动量的空间平滑权重
      spatial_force_weight : 归一化通道力图的四邻域空间平滑权重
      concavity_weight     : 相邻段斜率增加惩罚权重（鼓励凹形饱和）
      last_knot_weight     : 最后拐点超过该通道数据最大 ADC 的惩罚权重
      full_scale_weight    : 全 4095 虚拟输入超出力上限的惩罚权重
      full_scale_ratio     : 全 4095 总力上限 = ratio × y_max
      slope_cap_factor     : 有界斜率上限系数（cap=factor×y_max/4095，None 关闭）
    命令行可覆盖：--init-params/--data/--out/--epochs/--lr/--reg/--starts/--split-mode，
    以及上述空间项对应的 --spatial-param-weight 等（默认取入口脚本传入值）。
    """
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
    parser.add_argument(
        "--starts",
        type=int,
        default=N_STARTS if default_starts is None else int(default_starts),
    )
    parser.add_argument(
        "--split-mode",
        choices=("group", "random"),
        default=default_split_mode,
    )
    # D 空间监督相关选项（默认由入口脚本决定；命令行可临时覆盖调试）
    parser.add_argument(
        "--spatial-param-weight",
        type=float,
        default=spatial_param_weight,
    )
    parser.add_argument(
        "--spatial-force-weight",
        type=float,
        default=spatial_force_weight,
    )
    parser.add_argument(
        "--concavity-weight",
        type=float,
        default=concavity_weight,
    )
    parser.add_argument(
        "--last-knot-weight",
        type=float,
        default=last_knot_weight,
    )
    parser.add_argument(
        "--full-scale-weight",
        type=float,
        default=full_scale_weight,
    )
    parser.add_argument(
        "--full-scale-ratio",
        type=float,
        default=full_scale_ratio,
    )
    parser.add_argument(
        "--slope-cap-factor",
        type=float,
        default=0.0 if slope_cap_factor is None else float(slope_cap_factor),
    )
    args = parser.parse_args()

    if args.epochs <= 0 or args.lr <= 0 or args.starts <= 0 or args.reg < 0:
        raise ValueError("epochs、lr、starts必须大于0，reg不能小于0。")
    if any(weight < 0 for weight in (
        args.spatial_param_weight,
        args.spatial_force_weight,
        args.concavity_weight,
        args.last_knot_weight,
        args.full_scale_weight,
    )):
        raise ValueError("空间监督权重不能小于0。")

    # 固定随机种子：数据划分与多起点扰动都可复现（CPU/GPU 浮点细节除外）
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    init_params, num_segments = load_initial_params(args.init_params)
    X, y, source_rows = load_training_data(args.data)
    # 训练数据的 ADC 通道数必须与参数矩阵行数（=传感器通道数）一致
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
        patience=PATIENCE if patience is None else int(patience),
        anchor_per_start=anchor_per_start,
        legacy_validation=legacy_validation,
        spatial_param_weight=args.spatial_param_weight,
        spatial_force_weight=args.spatial_force_weight,
        concavity_weight=args.concavity_weight,
        last_knot_weight=args.last_knot_weight,
        full_scale_weight=args.full_scale_weight,
        full_scale_ratio=args.full_scale_ratio,
        slope_cap_factor=(
            args.slope_cap_factor if args.slope_cap_factor > 0 else None
        ),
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
