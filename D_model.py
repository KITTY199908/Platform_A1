"""
独立的 8 段 hinge 首阶段优化模型。

设计目标：
1. Q7.csv 到 initial_params_192x16.csv 的转换由 MATLAB 完成。
2. Python 只读取 16 列初始参数，执行优化并生成优化结果文件。
3. 永久保存初始 8 段状态、优化后状态和可继续训练的检查点。

参数列：
    [b, s1, ..., s8, k1, ..., k7]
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
ADC_MAX_VALUE = 4095
EPOCHS = 5000
LEARNING_RATE = 0.03
REGULARIZATION = 1e-6
N_STARTS = 10
WARMUP_RATIO = 0.10
FREEZE_K_RATIO = 0.3
EVAL_EVERY = 100
LBFGS_STEPS = 60
VAL_RATIO = 0.20
PATIENCE = 10
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_SEGMENTS = 8
NUM_SLOPES = NUM_SEGMENTS
NUM_KNOTS = NUM_SEGMENTS - 1
NUM_PARAMS = 1 + NUM_SLOPES + NUM_KNOTS
EIGHT_SEGMENT_MIN_K_GAP = 25.0

SLOPE_COLUMNS = [f"s{i}" for i in range(1, NUM_SLOPES + 1)]
KNOT_COLUMNS = [f"k{i}" for i in range(1, NUM_KNOTS + 1)]
PARAM_COLUMNS = ["b"] + SLOPE_COLUMNS + KNOT_COLUMNS

DEFAULT_OUTPUT_DIR = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\D_First_model_debug"
)
DEFAULT_INITIAL_PARAMS = os.path.join(
    DEFAULT_OUTPUT_DIR,
    "initial_params_192x16.csv",
)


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


def load_training_data(path):
    """读取第1列力值和后续192列ADC，并保留原始CSV行号。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到训练数据：{path}")

    df = read_csv_auto_encoding(path)
    df.columns = [str(column).strip() for column in df.columns]
    expected_columns = NUM_CHANNELS + 1
    if df.shape[1] < expected_columns:
        raise ValueError(
            f"训练数据至少需要{expected_columns}列"
            f"（1列force + {NUM_CHANNELS}列ADC），"
            f"实际为{df.shape[1]}列。"
        )

    y = pd.to_numeric(
        df.iloc[:, 0], errors="coerce"
    ).to_numpy(dtype=np.float32)
    X = df.iloc[:, 1:1 + NUM_CHANNELS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float32)

    valid_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X = X[valid_mask]
    y = y[valid_mask]
    # pandas索引从0开始；CSV第1行是表头，因此第1条数据对应物理行2。
    source_rows = np.flatnonzero(valid_mask) + 2
    if len(y) < 10:
        raise ValueError(f"有效样本只有{len(y)}条，至少需要10条。")

    print(f"有效样本：{len(y)}")
    print(f"X形状：{X.shape}")
    print(f"力值范围：{y.min():.6f} ~ {y.max():.6f} N")
    print(f"ADC范围：{X.min():.3f} ~ {X.max():.3f}")
    return X, y, source_rows


def load_parameter_file(path):
    """读取 MATLAB 生成的16列8段参数文件。"""
    df = read_csv_auto_encoding(path)
    numeric = df.apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=np.float32
    )
    if numeric.shape[1] != NUM_PARAMS:
        raise ValueError(
            f"参数文件应包含{NUM_PARAMS}列，实际为{numeric.shape[1]}列。"
            "\n请先运行 D_Q7_to_initial_params_192x16.m。"
        )
    if numeric.shape[0] != NUM_CHANNELS:
        raise ValueError(
            f"参数文件应有{NUM_CHANNELS}行，实际为{numeric.shape[0]}行。"
        )
    if not np.all(np.isfinite(numeric)):
        raise ValueError("参数文件中存在NaN/Inf。")
    if np.any(numeric[:, 1:9] <= 0.0):
        raise ValueError("16列参数中的8段斜率必须全部大于0。")
    if np.any(np.diff(numeric[:, 9:16], axis=1) <= 0.0):
        raise ValueError("16列参数中的7个拐点必须严格递增。")
    return numeric.copy()


class EightSegmentHingeModel(nn.Module):
    """8段分段线性 hinge，优化参数可继续作为下一阶段初值。"""

    def __init__(self, init_params, reg_anchor=None):
        super().__init__()
        init = np.asarray(init_params, dtype=np.float32)
        if init.shape != (NUM_CHANNELS, NUM_PARAMS):
            raise ValueError(
                f"8段参数形状应为 {(NUM_CHANNELS, NUM_PARAMS)}，"
                f"实际为 {init.shape}"
            )
        if reg_anchor is None:
            reg_anchor = init
        reg_anchor = np.asarray(reg_anchor, dtype=np.float32)
        if reg_anchor.shape != init.shape:
            raise ValueError("回归锚点参数形状与初始参数不一致。")

        unconstrained = np.empty(init.shape, dtype=np.float64)
        eps = 1e-6
        for i in range(1, 1 + NUM_SLOPES):
            value = np.clip(init[:, i], eps, None)
            unconstrained[:, i] = value + np.log(-np.expm1(-value))
        for i in range(1 + NUM_SLOPES, NUM_PARAMS):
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
            "anchor", torch.tensor(reg_anchor, dtype=torch.float32)
        )
        self.params = nn.ParameterList([
            nn.Parameter(
                torch.tensor(unconstrained[:, i], dtype=torch.float32)
            )
            for i in range(NUM_PARAMS)
        ])
        self.params[0].requires_grad = False

    def _constrained(self):
        slopes = [
            torch.nn.functional.softplus(self.params[i]) + 1e-6
            for i in range(1, 1 + NUM_SLOPES)
        ]
        knots = [
            ADC_MAX_VALUE * torch.sigmoid(self.params[i])
            for i in range(1 + NUM_SLOPES, NUM_PARAMS)
        ]
        return slopes, knots

    def forward(self, x):
        slopes, knots = self._constrained()
        slopes = [value.unsqueeze(0) for value in slopes]
        knots = [value.unsqueeze(0) for value in knots]

        xp = torch.relu(x)
        raw = slopes[0] * xp
        for segment in range(1, NUM_SEGMENTS):
            raw = raw + (
                slopes[segment] - slopes[segment - 1]
            ) * torch.relu(xp - knots[segment - 1])
        return torch.clamp(raw, min=0.0)

    def get_params(self):
        with torch.no_grad():
            slopes, knots = self._constrained()
            zeros = torch.zeros_like(slopes[0])
            values = [zeros, *slopes, *knots]
            return torch.stack(values, dim=1).cpu().numpy()

    def reg_loss(self, weight):
        with torch.no_grad():
            anchor = self.anchor
        slopes, knots = self._constrained()
        current = torch.stack([*slopes, *knots], dim=1)
        target = anchor[:, 1:]
        return weight * sum(
            torch.mean((current[:, i] - target[:, i]) ** 2)
            for i in range(current.shape[1])
        )


class EightSegmentWorker:
    MIN_K_GAP = EIGHT_SEGMENT_MIN_K_GAP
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
        initial_params,
        epochs,
        lr,
        reg,
        n_starts,
        source_rows,
    ):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.init_params = np.asarray(init_params, dtype=np.float32)
        self.initial_params = np.asarray(initial_params, dtype=np.float32)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_starts = int(n_starts)
        self.source_rows = np.asarray(source_rows, dtype=np.int64)
        self.weights = None

    @staticmethod
    def evaluate_model(model, X, y, source_rows):
        model.eval()
        with torch.no_grad():
            x_tensor = torch.as_tensor(
                X, dtype=torch.float32, device=DEVICE
            )
            channel_pred = model(x_tensor).cpu().numpy()
            pred = channel_pred.sum(axis=1)
            y_true = np.asarray(y)
            residual = pred - y_true
            ss_res = np.sum(residual ** 2)
            ss_tot = np.sum((y_true - y_true.mean()) ** 2)
            return {
                "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0,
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
        channel_output = model(X)
        pred = channel_output.sum(dim=1)
        target = Y.squeeze(1)
        force_weight = 1.0 / (target + 1.0)
        mse = torch.mean(
            (pred - target) ** 2
            * force_weight
            * self.weights
        )

        _, knots = model._constrained()
        order_loss = 5.0 * sum(
            torch.relu(self.MIN_K_GAP - (knots[i + 1] - knots[i]))
            for i in range(NUM_KNOTS - 1)
        ).mean()
        loss = mse + order_loss + model.reg_loss(reg_value)
        return loss, mse, order_loss

    def _train_one(
        self,
        X,
        Y,
        X_val,
        Y_val,
        init_params,
        start_idx,
    ):
        model = EightSegmentHingeModel(
            init_params,
            reg_anchor=self.initial_params,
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

        freeze_until = int(self.FREEZE_K_RATIO * self.epochs)
        for parameter in model.params[1 + NUM_SLOPES:]:
            parameter.requires_grad = False

        best_val_loss = float("inf")
        best_params = model.get_params()
        best_state = copy.deepcopy(model.state_dict())
        warmup_until = max(1, int(self.WARMUP_RATIO * self.epochs))
        base_lr = self.lr
        no_improve = 0

        print(f"\n[起点 {start_idx + 1}] 开始8段训练")
        for epoch in range(self.epochs):
            model.train()
            if epoch < warmup_until:
                cur_lr = base_lr * (epoch + 1) / warmup_until
                for group in optimizer.param_groups:
                    group["lr"] = cur_lr

            if epoch == freeze_until:
                for parameter in model.params[1 + NUM_SLOPES:]:
                    parameter.requires_grad = True
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * 0.3
                print(f"[起点 {start_idx + 1}] 解冻7个拐点")

            optimizer.zero_grad(set_to_none=True)
            reg_value = self.reg
            if epoch / self.epochs > 0.3:
                decay = 1.0 - 0.9 * min(
                    1.0,
                    max(0.0, (epoch / self.epochs - 0.3) * 1.43),
                )
                reg_value = self.reg * decay

            loss, mse, order_loss = self._loss(model, X, Y, reg_value)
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
                else:
                    no_improve += 1

                print(
                    f"[起点 {start_idx + 1}] "
                    f"epoch={epoch:5d}/{self.epochs} | "
                    f"loss={loss.item():.8e} | "
                    f"mse={mse.item():.8e} | "
                    f"knot_order={order_loss.item():.8e} | "
                    f"val_mse={val_loss:.8e}"
                )
                if no_improve >= self.PATIENCE:
                    break

        model.load_state_dict(best_state)
        try:
            lbfgs_params = [
                parameter
                for parameter in model.parameters()
                if parameter.requires_grad
            ]
            lbfgs = optim.LBFGS(
                lbfgs_params,
                lr=0.1,
                max_iter=self.LBFGS_STEPS,
                line_search_fn="strong_wolfe",
            )

            def closure():
                lbfgs.zero_grad()
                loss, _, _ = self._loss(model, X, Y, self.reg)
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
            print(f"[起点 {start_idx + 1}] LBFGS失败，保留AdamW结果：{exc}")

        model.load_state_dict(best_state)
        evaluation = {
            "all": self.evaluate_model(
                model,
                self.X,
                self.y,
                self.source_rows,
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
        rng = np.random.default_rng(RANDOM_SEED)
        indices = rng.permutation(len(self.y))
        n_val = max(2, int(self.VAL_RATIO * len(self.y)))
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        self.train_idx = train_idx
        self.val_idx = val_idx

        X_train = self.X[train_idx]
        y_train = self.y[train_idx]
        X_val = self.X[val_idx]
        y_val = self.y[val_idx]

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

        print(f"训练集：{len(train_idx)}，验证集：{len(val_idx)}")
        global_best = None

        for start_idx in range(self.n_starts):
            init = self.init_params.copy()
            if start_idx > 0:
                init[:, 9:16] += rng.uniform(
                    -300.0, 300.0, size=(len(init), NUM_KNOTS)
                )
                init[:, 1:9] *= rng.uniform(
                    0.7, 1.3, size=(len(init), NUM_SLOPES)
                )
                init[:, 9:16] = np.clip(
                    init[:, 9:16], 0.0, ADC_MAX_VALUE
                )
                for channel in range(len(init)):
                    knots = np.sort(init[channel, 9:16])
                    for i in range(1, NUM_KNOTS):
                        if knots[i] - knots[i - 1] < self.MIN_K_GAP:
                            knots[i] = knots[i - 1] + self.MIN_K_GAP
                    init[channel, 9:16] = np.clip(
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

        return global_best


def save_checkpoint(
    path,
    initial_params,
    optimized_params,
    model_state_dict=None,
):
    initial_model = EightSegmentHingeModel(
        initial_params,
        reg_anchor=initial_params,
    )
    checkpoint = {
        "format_version": 1,
        "num_segments": NUM_SEGMENTS,
        "num_params": NUM_PARAMS,
        "min_k_gap": EIGHT_SEGMENT_MIN_K_GAP,
        "initial_params": torch.as_tensor(
            initial_params, dtype=torch.float32
        ).cpu(),
        "optimized_params": torch.as_tensor(
            optimized_params, dtype=torch.float32
        ).cpu(),
        "initial_model_state_dict": {
            key: value.detach().cpu()
            for key, value in initial_model.state_dict().items()
        },
    }
    if model_state_dict is not None:
        optimized_state = {
            key: value.detach().cpu()
            for key, value in model_state_dict.items()
        }
        checkpoint["optimized_model_state_dict"] = optimized_state
        checkpoint["model_state_dict"] = optimized_state
    torch.save(checkpoint, path)


def save_results(
    result,
    initial_params,
    output_dir,
    args,
):
    os.makedirs(output_dir, exist_ok=True)
    optimized_params = np.asarray(result["params"], dtype=np.float32)
    optimized_params[:, 0] = 0.0

    optimized_path = os.path.join(
        output_dir, "optimized_params_192x16.csv"
    )
    pd.DataFrame(
        optimized_params, columns=PARAM_COLUMNS
    ).to_csv(optimized_path, index=False, encoding="utf-8-sig")

    evaluation = result["evaluation"]
    all_evaluation = evaluation["all"]
    train_evaluation = evaluation["train"]
    validation_evaluation = evaluation["validation"]

    split_column = np.full(len(all_evaluation["true_values"]), "train")
    split_column[result["val_idx"]] = "validation"
    prediction_path = os.path.join(
        output_dir, "training_predictions.csv"
    )
    pd.DataFrame({
        "split": split_column,
        "source_row": all_evaluation["source_rows"],
        "true_force_N": all_evaluation["true_values"],
        "pred_force_N": all_evaluation["predictions"],
        "error_N": all_evaluation["signed_errors"],
        "abs_error_N": all_evaluation["absolute_errors"],
    }).to_csv(prediction_path, index=False, encoding="utf-8-sig")

    top_count = min(10, len(all_evaluation["absolute_errors"]))
    top_indices = np.argsort(
        -all_evaluation["absolute_errors"],
        kind="stable",
    )[:top_count]
    top10 = pd.DataFrame({
        "rank": np.arange(1, top_count + 1),
        "source_row": all_evaluation["source_rows"][top_indices],
        "split": split_column[top_indices],
        "true_force_N": all_evaluation["true_values"][top_indices],
        "pred_force_N": all_evaluation["predictions"][top_indices],
        "error_N": all_evaluation["signed_errors"][top_indices],
        "abs_error_N": all_evaluation["absolute_errors"][top_indices],
    })

    checkpoint_path = os.path.join(
        output_dir, "first_model_checkpoint.pt"
    )
    save_checkpoint(
        checkpoint_path,
        initial_params,
        optimized_params,
        result.get("model_state_dict"),
    )

    metrics = {
        "best_start": int(result["start_idx"] + 1),
        "best_validation_loss": float(result["val_loss"]),
        "num_segments": NUM_SEGMENTS,
        "min_k_gap": EIGHT_SEGMENT_MIN_K_GAP,
        "epochs": args.epochs,
        "lr": args.lr,
        "regularization": args.reg,
        "starts": args.starts,
    }
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    def print_summary(name, item):
        print(
            f"{name}: R2={item['R2']:.8f} | "
            f"MAE={item['MAE']:.8f} N | "
            f"RMSE={item['RMSE']:.8f} N | "
            f"MaxError={item['MaxError']:.8f} N"
        )

    print("\n预测误差汇总")
    print_summary("总体", all_evaluation)
    print_summary("训练集", train_evaluation)
    print_summary("验证集", validation_evaluation)
    print("\n最大10个预测误差")
    for row in top10.itertuples(index=False):
        print(
            f"{row.rank:2d}. CSV行={row.source_row} | "
            f"split={row.split} | "
            f"true={row.true_force_N:.8f} N | "
            f"pred={row.pred_force_N:.8f} N | "
            f"error={row.error_N:.8f} N | "
            f"abs_error={row.abs_error_N:.8f} N"
        )
    print(f"优化后8段参数：{optimized_path}")
    print(f"预测结果：{prediction_path}")
    print(f"可恢复检查点：{checkpoint_path}")
    print(f"指标：{metrics_path}")


def resolve_initial_params(args):
    if args.resume_checkpoint:
        checkpoint = torch.load(
            args.resume_checkpoint,
            map_location="cpu",
        )
        initial = checkpoint["initial_params"].numpy()
        resume = checkpoint["optimized_params"].numpy()
        return initial, resume, "checkpoint"

    if not os.path.isfile(args.init_params):
        raise FileNotFoundError(
            f"找不到16列初始参数：{args.init_params}\n"
            "请先运行D_Q7_to_initial_params_192x16.m生成该文件。"
        )
    initial = load_parameter_file(args.init_params)
    return initial, initial.copy(), "MATLAB initial_params_192x16.csv"


def main():
    parser = argparse.ArgumentParser(
        description="读取MATLAB生成的16列初值并执行8段hinge优化"
    )
    parser.add_argument(
        "--data",
        default=r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\training_data.csv",
    )
    parser.add_argument(
        "--init-params",
        default=DEFAULT_INITIAL_PARAMS,
        help="MATLAB生成的initial_params_192x16.csv",
    )
    parser.add_argument(
        "--resume-checkpoint",
        default=None,
        help="从first_model_checkpoint.pt继续优化",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--reg", type=float, default=REGULARIZATION)
    parser.add_argument("--starts", type=int, default=N_STARTS)
    args = parser.parse_args()

    if args.epochs <= 0 or args.lr <= 0 or args.starts <= 0 or args.reg < 0:
        raise ValueError("epochs、lr、starts必须大于0，reg不能小于0。")

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    initial_params, resume_params, source = resolve_initial_params(args)
    print(f"初始参数来源：{source}")

    X, y, source_rows = load_training_data(args.data)
    if X.shape[1] != NUM_CHANNELS:
        raise ValueError(
            f"训练数据应有{NUM_CHANNELS}个ADC通道，实际为{X.shape[1]}。"
        )

    start_time = time.time()
    worker = EightSegmentWorker(
        X=X,
        y=y,
        init_params=resume_params,
        initial_params=initial_params,
        epochs=args.epochs,
        lr=args.lr,
        reg=args.reg,
        n_starts=args.starts,
        source_rows=source_rows,
    )
    result = worker.run()
    save_results(result, initial_params, args.out, args)
    print(f"总耗时：{time.time() - start_time:.2f}秒")


if __name__ == "__main__":
    main()
