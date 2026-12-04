import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import serial
import serial.tools.list_ports
import threading
import time
from datetime import datetime
import queue
import struct
import csv
import os
import numpy as np
import pandas as pd

# 导入matplotlib用于绘图
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# Modbus RTU
from pymodbus.client import ModbusSerialClient

# PyTorch导入
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("警告：未检测到 PyTorch")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ADC 上限（12bit）
ADC_MAX_VALUE = 4095.0


class HingeCalibration:
    """分段线性校准模型（含 k 越界夹取 与 逐通道非负）★ b 恒为 0"""

    def __init__(self):
        self.params = None
        self.loaded = False
        self.num_channels = 0

    def load(self, path):
        """加载CSV校准文件（★ b 恒为 0，从 CSV 读取仅作参考，忽略）"""
        try:
            df = pd.read_csv(path, encoding='gbk', header=None, skiprows=1)
            params = []
            for i in range(len(df)):
                row = df.iloc[i]
                s1 = float(row[6])
                s2 = float(row[9])
                s3 = float(row[12])
                s4 = float(row[15])

                eps = 1e-10
                k1 = (float(row[10]) - float(row[7])) / (s1 - s2) if abs(s1 - s2) > eps else 0
                k2 = (float(row[13]) - float(row[10])) / (s2 - s3) if abs(s2 - s3) > eps else 0
                k3 = (float(row[16]) - float(row[13])) / (s3 - s4) if abs(s3 - s4) > eps else 0

                # 尝试从 CSV 第 1/2/3 列读取 k（如果原文件存了 k），否则用反算
                try:
                    k1_csv = float(row[1]); k2_csv = float(row[2]); k3_csv = float(row[3])
                    if k1_csv > 0 or k2_csv > 0 or k3_csv > 0:
                        k1, k2, k3 = k1_csv, k2_csv, k3_csv
                except Exception:
                    pass

                k1 = min(max(k1, 0.0), ADC_MAX_VALUE)
                k2 = min(max(k2, 0.0), ADC_MAX_VALUE)
                k3 = min(max(k3, 0.0), ADC_MAX_VALUE)

                # ★ b 恒为 0
                params.append([0.0, s1, s2, s3, s4, k1, k2, k3])

            self.params = np.array(params, dtype=float)
            self.num_channels = len(params)
            self.loaded = True
            return True, f"加载{len(params)}通道 (b≡0)"
        except Exception as e:
            return False, str(e)

    def calc(self, ch, adc):
        """计算单通道力值（★ b≡0，保证非负，拐点限制在量程内）"""
        if not self.loaded or ch >= len(self.params):
            return 0.0

        _, s1, s2, s3, s4, k1, k2, k3 = self.params[ch]
        # b 恒为 0

        k1 = min(max(k1, 0.0), ADC_MAX_VALUE)
        k2 = min(max(k2, 0.0), ADC_MAX_VALUE)
        k3 = min(max(k3, 0.0), ADC_MAX_VALUE)

        r = s1 * adc
        r += (s2 - s1) * max(0, adc - k1)
        r += (s3 - s2) * max(0, adc - k2)
        r += (s4 - s3) * max(0, adc - k3)

        return max(0.0, r)

    def total(self, adcs):
        """计算总力值"""
        if not self.loaded:
            return 0.0
        return sum(self.calc(i, adcs[i]) for i in range(min(len(adcs), len(self.params))))

    def save(self, save_path, template_path=None):
        """保存校准参数（★ b 由 0 反算 b2~b4，仅作文件格式兼容；b1 恒为 0）"""
        if not self.loaded:
            return False, "未加载校准参数"

        try:
            params = np.array(self.params, dtype=float)
            if params.ndim == 1:
                params = params.reshape(1, -1)
            for i in range(5, 8):
                params[:, i] = np.clip(params[:, i], 0.0, ADC_MAX_VALUE)

            if template_path and os.path.exists(template_path):
                with open(template_path, 'r', encoding='gbk') as f:
                    lines = f.readlines()

                if len(lines) > 1 and lines[0].strip():
                    df = pd.read_csv(template_path, encoding='gbk', header=None, skiprows=1)
                    has_header = True
                    header_line = lines[0]
                else:
                    df = pd.read_csv(template_path, encoding='gbk', header=None)
                    has_header = False
                    header_line = None

                num_channels = min(len(params), len(df))
                while df.shape[1] < 17:
                    df[len(df.columns)] = 0.0

                for i in range(num_channels):
                    _, s1, s2, s3, s4, k1, k2, k3 = params[i]
                    # b 恒为 0，反算 b2/b3/b4 仅作文件兼容
                    b1 = 0.0
                    b2 = k1 * (s1 - s2)
                    b3 = k1 * (s1 - s2) + k2 * (s2 - s3)
                    b4 = k1 * (s1 - s2) + k2 * (s2 - s3) + k3 * (s3 - s4)

                    df.iloc[i, 1] = k1
                    df.iloc[i, 2] = k2
                    df.iloc[i, 3] = k3
                    df.iloc[i, 6] = s1
                    df.iloc[i, 7] = b1
                    df.iloc[i, 9] = s2
                    df.iloc[i, 10] = b2
                    df.iloc[i, 12] = s3
                    df.iloc[i, 13] = b3
                    df.iloc[i, 15] = s4
                    df.iloc[i, 16] = b4

                if has_header and header_line:
                    with open(save_path, 'w', encoding='gbk') as f:
                        f.write(header_line)
                    df.to_csv(save_path, mode='a', index=False, header=False, encoding='gbk')
                else:
                    df.to_csv(save_path, index=False, header=False, encoding='gbk')

                return True, "已基于模板保存 (b≡0)"
            else:
                rows = []
                for i in range(len(params)):
                    _, s1, s2, s3, s4, k1, k2, k3 = params[i]
                    b1 = 0.0
                    b2 = k1 * (s1 - s2)
                    b3 = k1 * (s1 - s2) + k2 * (s2 - s3)
                    b4 = k1 * (s1 - s2) + k2 * (s2 - s3) + k3 * (s3 - s4)

                    row = [0.0] * 20
                    row[1], row[2], row[3] = k1, k2, k3
                    row[6], row[7] = s1, b1
                    row[9], row[10] = s2, b2
                    row[12], row[13] = s3, b3
                    row[15], row[16] = s4, b4
                    rows.append(row)

                pd.DataFrame(rows).to_csv(save_path, index=False, header=False, encoding='gbk')
                return True, "已创建新文件保存 (b≡0)"

        except Exception as e:
            return False, str(e)

    # ============================================================
    # ★★★ 动态校准：b≡0，分段修正，不破坏大力区 ★★★
    # ============================================================
    @staticmethod
    def _marginal_to_cumulative(m):
        """边际斜率 m1..m4 -> 累计系数 s1..s4（s = cumsum(m)）"""
        return np.cumsum(np.asarray(m, dtype=float))

    @staticmethod
    def _cumulative_to_marginal(s):
        """累计系数 s1..s4 -> 边际斜率 m1..m4（m1=s1, m2=s2-s1, ...）"""
        s = np.asarray(s, dtype=float)
        return np.array([s[0], s[1] - s[0], s[2] - s[1], s[3] - s[2]], dtype=float)

    def _segment_of_adc(self, ch, adc):
        """判断 ADC 落在哪个区段：0=第1段(<k1), 1=第2段, 2=第3段, 3=第4段(>=k3)"""
        _, s1, s2, s3, s4, k1, k2, k3 = self.params[ch]
        if adc < k1:
            return 0
        elif adc < k2:
            return 1
        elif adc < k3:
            return 2
        else:
            return 3

    def dynamic_calibrate_segment(self, adcs, target_force):
        """
        ★ 推荐：只修正"砝码 ADC 落在的主响应段"的边际斜率，
        通过平移后续累计系数保证其它段边际斜率不变 → 大力区标定不受破坏。
        b 恒为 0。

        返回 (成功, 信息, 调整前力值, 调整后力值)
        """
        if not self.loaded:
            return False, "未加载校准参数", 0.0, 0.0

        adcs = np.asarray(adcs, dtype=float)
        n = min(len(adcs), len(self.params))
        if n == 0:
            return False, "无有效通道", 0.0, 0.0

        f_current = sum(self.calc(i, adcs[i]) for i in range(n))
        if f_current < 1e-9:
            return False, ("当前合力≈0，无法校准。请确认砝码已放置且 ADC 有响应"
                           "（若 ADC 低于死区阈值也会导致力值为 0）"), f_current, f_current

        # ---- 定位每个有响应通道的区段，并统计各段贡献 ----
        seg_force = np.zeros(4)
        seg_channels = [[] for _ in range(4)]
        for i in range(n):
            x = adcs[i]
            if x <= 0:
                continue
            fi = self.calc(i, x)
            if fi <= 1e-9:
                continue
            ell = self._segment_of_adc(i, x)
            seg_force[ell] += fi
            seg_channels[ell].append(i)

        if seg_force.sum() < 1e-9:
            return False, "无通道有响应，无法校准", f_current, f_current

        main_seg = int(np.argmax(seg_force))
        if seg_force[main_seg] < 1e-9:
            return False, "主响应段力值≈0", f_current, f_current

        # ---- 用合力比例求 β（因为整条合力主要由主段贡献） ----
        beta = target_force / f_current
        if beta < 0.2 or beta > 10.0:
            return False, f"β={beta:.4f} 超出安全范围 [0.2, 10.0]", f_current, f_current

        # ---- 只改主段通道的边际斜率 ----
        for i in seg_channels[main_seg]:
            s = self.params[i, 1:5].copy()
            m = self._cumulative_to_marginal(s)
            if m[main_seg] <= 1e-12:
                continue
            m[main_seg] = beta * m[main_seg]
            m = np.maximum(m, 0.0)
            self.params[i, 1:5] = self._marginal_to_cumulative(m)

        f_after = sum(self.calc(i, adcs[i]) for i in range(n))
        seg_name = ["第1段(小力)", "第2段", "第3段", "第4段(大力)"][main_seg]
        return True, f"修正主响应段 {seg_name} (段{main_seg+1}), β={beta:.6f}", f_current, f_after

    def dynamic_calibrate_by_segment_distribution(self, adcs, target_force):
        """
        按各段贡献比例分配 ΔF，对每个通道的每段边际斜率分别缩放。
        更适合"多个区段同时有偏差"的场景。b 恒为 0。
        """
        if not self.loaded:
            return False, "未加载校准参数", 0.0, 0.0

        adcs = np.asarray(adcs, dtype=float)
        n = min(len(adcs), len(self.params))
        if n == 0:
            return False, "无有效通道", 0.0, 0.0

        f_current = sum(self.calc(i, adcs[i]) for i in range(n))
        if f_current < 1e-9:
            return False, "当前合力≈0，无法校准", f_current, f_current

        # 各段贡献：段 ℓ 贡献 = m_ℓ · max(0, x - k_{ℓ-1})
        seg_contrib = np.zeros((n, 4))
        for i in range(n):
            x = adcs[i]
            if x <= 0:
                continue
            s = self.params[i, 1:5].copy()
            k = self.params[i, 5:8].copy()
            m = self._cumulative_to_marginal(s)
            seg_contrib[i, 0] = m[0] * x
            seg_contrib[i, 1] = m[1] * max(0.0, x - k[0])
            seg_contrib[i, 2] = m[2] * max(0.0, x - k[1])
            seg_contrib[i, 3] = m[3] * max(0.0, x - k[2])

        seg_total = seg_contrib.sum(axis=0)
        if seg_total.sum() < 1e-9:
            return False, "各段贡献均为0", f_current, f_current

        delta_F = target_force - f_current

        # 各段缩放因子 β_ℓ = 1 + ΔF_ℓ / F_seg_ℓ（ΔF_ℓ 按贡献比例分配）
        beta = np.ones(4)
        for ell in range(4):
            if seg_total[ell] > 1e-9:
                delta_ell = delta_F * (seg_total[ell] / seg_total.sum())
                beta[ell] = 1.0 + delta_ell / seg_total[ell]
        beta = np.clip(beta, 0.2, 5.0)

        for i in range(n):
            s = self.params[i, 1:5].copy()
            m = self._cumulative_to_marginal(s)
            m = m * beta
            m = np.maximum(m, 0.0)
            self.params[i, 1:5] = self._marginal_to_cumulative(m)

        f_after = sum(self.calc(i, adcs[i]) for i in range(n))
        return True, f"按段分配 β={np.round(beta, 4).tolist()}, ΔF={delta_F:.4f}", f_current, f_after

    def dynamic_calibrate_scale(self, adcs, target_force):
        """
        全局缩放斜率（备用，不推荐：会破坏大力区已标定值）。
        b 恒为 0。
        """
        if not self.loaded:
            return False, "未加载校准参数", 0.0, 0.0

        adcs = np.asarray(adcs, dtype=float)
        n = min(len(adcs), len(self.params))
        if n == 0:
            return False, "无有效通道", 0.0, 0.0

        f_current = sum(self.calc(i, adcs[i]) for i in range(n))
        if f_current < 1e-9:
            return False, "当前合力≈0，无法校准", f_current, f_current

        alpha = target_force / f_current
        if alpha < 0.2 or alpha > 5.0:
            return False, f"α={alpha:.4f} 超出安全范围 [0.2, 5.0]", f_current, f_current

        self.params[:, 1:5] *= alpha
        self.params[:, 1:5] = np.maximum(self.params[:, 1:5], 0.0)

        f_after = sum(self.calc(i, adcs[i]) for i in range(n))
        return True, f"全局缩放 α={alpha:.6f}", f_current, f_after


# ==================== PyTorch模型 ====================
if TORCH_AVAILABLE:
    class LearnableHingeModel(nn.Module):
        """带上下界约束的可学习分段线性(hinge)模型 ★ b 恒为 0"""

        K_MAX = ADC_MAX_VALUE

        def __init__(self, init_params):
            super().__init__()
            init = np.asarray(init_params, dtype=np.float32)
            if init.ndim == 1:
                init = init.reshape(1, -1)

            init_unconstrained = np.empty_like(init)
            eps = 1e-6
            # 索引 0 是 b（恒为 0，不需要可学习），这里仍保留占位
            for i in [1, 2, 3, 4]:
                v = np.clip(init[:, i], eps, None)
                init_unconstrained[:, i] = np.log(np.expm1(v + eps))
            for i in [5, 6, 7]:
                p = np.clip(init[:, i] / self.K_MAX, eps, 1.0 - eps)
                init_unconstrained[:, i] = np.log(p / (1.0 - p))
            # b 位置直接置 0（不需要梯度）
            init_unconstrained[:, 0] = 0.0

            self.register_buffer('init', torch.tensor(init, dtype=torch.float32))
            self.params = nn.ParameterList([
                nn.Parameter(torch.tensor(init_unconstrained[:, i], dtype=torch.float32))
                for i in range(8)
            ])
            # 冻结 b 参数
            self.params[0].requires_grad = False

        def _constrained(self):
            sp = torch.nn.functional.softplus
            eps = 1e-6
            # ★ b 恒为 0
            b = torch.zeros_like(self.params[1])  # 与 s1 同形状
            s1, s2, s3, s4 = [sp(self.params[i]) + eps for i in range(1, 5)]
            k1 = self.K_MAX * torch.sigmoid(self.params[5])
            k2 = self.K_MAX * torch.sigmoid(self.params[6])
            k3 = self.K_MAX * torch.sigmoid(self.params[7])
            return b, s1, s2, s3, s4, k1, k2, k3

        def forward(self, x):
            b, s1, s2, s3, s4, k1, k2, k3 = self._constrained()
            b, s1, s2, s3, s4, k1, k2, k3 = [p.unsqueeze(0) for p in
                                             [b, s1, s2, s3, s4, k1, k2, k3]]
            xp = torch.relu(x)
            raw = (b + s1 * xp
                   + (s2 - s1) * torch.relu(xp - k1)
                   + (s3 - s2) * torch.relu(xp - k2)
                   + (s4 - s3) * torch.relu(xp - k3))
            return torch.clamp(raw, min=0.0)

        def get_params(self):
            with torch.no_grad():
                b, s1, s2, s3, s4, k1, k2, k3 = self._constrained()
                return np.array([p.cpu().numpy() for p in
                                 [b, s1, s2, s3, s4, k1, k2, k3]]).T

        def reg_loss(self, lam=0.01):
            curr = self._constrained()
            # b 恒为 0，跳过正则化
            return lam * sum(
                torch.mean((c - self.init[:, i]) ** 2)
                for i, c in enumerate(curr) if i != 0
            )


    class OptimWorker(threading.Thread):
        """优化工作线程（抗局部最优版：多起点 + 验证集早停 + 两阶段 + LBFGS 精调）"""

        MIN_K_GAP = 25.0
        WARMUP_RATIO = 0.10
        FREEZE_K_RATIO = 0.30
        EVAL_EVERY = 100
        LBFGS_STEPS = 60
        N_STARTS = 5
        VAL_RATIO = 0.20
        PATIENCE = 5

        def __init__(self, X, y, init_params, epochs=25000, lr=0.03, reg=0.000001,
                     callback=None, n_starts=None):
            super().__init__(daemon=True)
            self.X = X
            self.y = y
            self.init_params = init_params
            self.epochs = epochs
            self.lr = lr
            self.reg = reg
            self.callback = callback
            self.n_starts = n_starts if n_starts is not None else self.N_STARTS
            self._running = True
            self.lock = threading.Lock()
            self.update_frequency = max(1, epochs // 200)
            self._weights = None
            self.best_evaluation = None

        def stop(self):
            with self.lock:
                self._running = False

        def _is_running(self):
            with self.lock:
                return self._running

        def evaluate_model(self, model, X, y):
            with torch.no_grad():
                X_tensor = torch.tensor(X, dtype=torch.float32)
                y_tensor = torch.tensor(y, dtype=torch.float32)

                ch_pred = model(X_tensor).numpy()
                pred = ch_pred.sum(1)
                y_true = y_tensor.numpy()

                ss_res = np.sum((y_true - pred) ** 2)
                ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
                r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                mae = np.mean(np.abs(y_true - pred))
                rmse = np.sqrt(np.mean((y_true - pred) ** 2))
                mape = np.mean(np.abs((y_true - pred) / (y_true + 1e-8))) * 100
                max_error = np.max(np.abs(y_true - pred))

                return {
                    'R2': r2,
                    'MAE': mae,
                    'RMSE': rmse,
                    'MAPE': mape,
                    'MaxError': max_error,
                    'predictions': pred,
                    'true_values': y_true,
                    'min_channel_force': float(ch_pred.min()),
                }

        def _train_one(self, X, Y, X_val, Y_val, init_params, start_idx):
            model = LearnableHingeModel(init_params)
            # 只优化可训练参数（b 已冻结）
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = optim.AdamW(trainable, lr=self.lr, weight_decay=0.0)
            scheduler = ReduceLROnPlateau(opt, mode='min', factor=0.5,
                                          patience=20, threshold=1e-4, min_lr=1e-6)

            freeze_until = int(self.FREEZE_K_RATIO * self.epochs)
            for p in model.params[5:8]:
                p.requires_grad = False

            best_val_loss = float('inf')
            best_params = model.get_params()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

            warmup_until = max(1, int(self.WARMUP_RATIO * self.epochs))
            base_lr = self.lr

            last_update = -self.update_frequency
            no_improve = 0

            for epoch in range(self.epochs):
                if not self._is_running():
                    break

                if epoch < warmup_until:
                    cur_lr = base_lr * (epoch + 1) / warmup_until
                    for g in opt.param_groups:
                        g['lr'] = cur_lr

                if epoch == freeze_until:
                    for p in model.params[5:8]:
                        p.requires_grad = True
                    for g in opt.param_groups:
                        g['lr'] = base_lr * 0.3

                opt.zero_grad()
                ch_out = model(X)
                pred = ch_out.sum(1, keepdim=True)

                force_weight = 1.0 / (Y.squeeze(1) + 1.0)
                mse = torch.mean((pred - Y) ** 2 * force_weight * self._weights)
                neg_penalty = torch.mean(torch.relu(-ch_out))

                _, _, _, _, _, k1, k2, k3 = model._constrained()
                order_loss = 5.0 * (
                    torch.relu(self.MIN_K_GAP - (k2 - k1)) +
                    torch.relu(self.MIN_K_GAP - (k3 - k2))
                ).mean()

                reg = self.reg * (1.0 - 0.9 * min(1, max(0, (epoch / self.epochs - 0.3) * 1.43))) \
                    if epoch / self.epochs > 0.3 else self.reg

                loss = mse + 2 * neg_penalty + order_loss + model.reg_loss(reg)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step()
                scheduler.step(loss.item())

                if epoch % self.EVAL_EVERY == 0 or epoch == self.epochs - 1:
                    with torch.no_grad():
                        val_pred = model(X_val).sum(1)
                        val_loss = torch.mean((val_pred - Y_val) ** 2).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_params = model.get_params()
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= self.PATIENCE:
                            print(f"[起点 {start_idx + 1}] 验证 loss 连续 {self.PATIENCE} 次未降，提前结束")
                            break

                if epoch - last_update >= self.update_frequency or epoch == self.epochs - 1:
                    if self.callback:
                        overall = int(((start_idx + (epoch + 1) / self.epochs)
                                       / self.n_starts) * 100)
                        self.callback('progress', start_idx, overall,
                                      loss.item(), self.epochs)
                    last_update = epoch

            model.load_state_dict(best_state)

            if self._is_running():
                try:
                    lbfgs = torch.optim.LBFGS(
                        [p for p in model.parameters() if p.requires_grad],
                        lr=0.1, max_iter=self.LBFGS_STEPS,
                        line_search_fn='strong_wolfe'
                    )

                    def closure():
                        lbfgs.zero_grad()
                        ch_out = model(X)
                        pred = ch_out.sum(1, keepdim=True)
                        force_weight = 1.0 / (Y.squeeze(1) + 1.0)
                        mse = torch.mean((pred - Y) ** 2 * force_weight * self._weights)
                        neg_penalty = torch.mean(torch.relu(-ch_out))
                        _, _, _, _, _, k1, k2, k3 = model._constrained()
                        order_loss = 5.0 * (
                            torch.relu(self.MIN_K_GAP - (k2 - k1)) +
                            torch.relu(self.MIN_K_GAP - (k3 - k2))
                        ).mean()
                        loss = mse + 2 * neg_penalty + order_loss + model.reg_loss(self.reg)
                        loss.backward()
                        return loss

                    lbfgs.step(closure)

                    with torch.no_grad():
                        val_pred = model(X_val).sum(1)
                        val_loss = torch.mean((val_pred - Y_val) ** 2).item()
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_params = model.get_params()
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}
                except Exception as e:
                    print(f"LBFGS 精调失败（忽略）: {e}")

            model.load_state_dict(best_state)
            eval_result = self.evaluate_model(model, self.X, self.y)
            return best_params, best_val_loss, eval_result, best_state

        def run(self):
            try:
                X_np = self.X
                y_np = self.y

                rng = np.random.default_rng(42)
                idx = rng.permutation(len(y_np))
                n_val = max(2, int(self.VAL_RATIO * len(y_np)))
                val_idx, tr_idx = idx[:n_val], idx[n_val:]
                X_tr, y_tr = X_np[tr_idx], y_np[tr_idx]
                X_va, y_va = X_np[val_idx], y_np[val_idx]

                X_t = torch.tensor(X_tr, dtype=torch.float32)
                Y_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
                X_v = torch.tensor(X_va, dtype=torch.float32)
                Y_v = torch.tensor(y_va, dtype=torch.float32).unsqueeze(1)

                hist_y, bin_edges_y = np.histogram(y_tr, bins=50)
                w_y = 1.0 / (hist_y[np.clip(np.digitize(y_tr, bin_edges_y) - 1, 0, 49)] + 1)
                w_y = w_y * len(w_y) / w_y.sum()
                self._weights = torch.tensor(w_y, dtype=torch.float32).unsqueeze(1)

                if (hist_y == 0).sum() > 10:
                    print("警告：训练数据分布稀疏，可能陷入局部最优")

                global_best = None

                for s in range(self.n_starts):
                    if not self._is_running():
                        break

                    init = self.init_params.copy()
                    if s > 0:
                        n_ch = init.shape[0]
                        init[:, 5:8] += rng.uniform(-300, 300, size=(n_ch, 3))
                        init[:, 1:5] *= rng.uniform(0.7, 1.3, size=(n_ch, 4))
                        init[:, 5:8] = np.clip(init[:, 5:8], 0, ADC_MAX_VALUE)
                        for ch in range(n_ch):
                            kk = np.sort(init[ch, 5:8])
                            if kk[1] - kk[0] < self.MIN_K_GAP:
                                kk[1] = kk[0] + self.MIN_K_GAP
                            if kk[2] - kk[1] < self.MIN_K_GAP:
                                kk[2] = kk[1] + self.MIN_K_GAP
                            init[ch, 5:8] = np.clip(kk, 0, ADC_MAX_VALUE)

                    # ★ b 恒为 0
                    init[:, 0] = 0.0

                    print(f"[多起点] 起点 {s + 1}/{self.n_starts} ...")
                    params, val_loss, eval_res, state = self._train_one(
                        X_t, Y_t, X_v, Y_v, init, s
                    )

                    if global_best is None or val_loss < global_best[1]:
                        global_best = (params, val_loss, eval_res, state, s)
                        print(f"[多起点] 起点 {s + 1} 刷新最佳: val_loss={val_loss:.6f}, "
                              f"R²={eval_res['R2']:.4f}")

                if global_best is None:
                    if self.callback:
                        self.callback('error', None, None, "所有起点均被中断")
                    return

                best_params, best_val_loss, best_eval, best_state, best_start = global_best
                self.best_evaluation = best_eval

                print(f"[多起点] 最终采用起点 {best_start + 1}, "
                      f"val_loss={best_val_loss:.6f}, R²={best_eval['R2']:.4f}")

                if self.callback:
                    self.callback('finished', best_params, best_val_loss, best_eval)

            except Exception as e:
                import traceback
                if self.callback:
                    self.callback('error', None, None,
                                  f"{str(e)}\n{traceback.format_exc()}")


class PressureThread(threading.Thread):
    """压力机串口读取线程"""

    def __init__(self, callback):
        super().__init__(daemon=True)
        self.callback = callback
        self.port = None
        self.running = False
        self.data_enabled = False
        self.lock = threading.Lock()
        self.start_t = None

    def connect(self, port_name):
        try:
            self.port = serial.Serial(port_name, 2400, timeout=0.05)
            self.running = True
            self.data_enabled = False
            self.start_t = time.time()
            self.start()
            return True
        except Exception as e:
            print(f"压力机连接失败: {e}")
            return False

    def disconnect(self):
        self.running = False
        self.data_enabled = False
        if self.port and self.port.is_open:
            self.port.close()
            self.port = None

    def set_data_enabled(self, enabled):
        self.data_enabled = enabled

    def run(self):
        while self.running:
            if self.port and self.port.is_open:
                try:
                    self.port.write(b"\xF9")
                    d = self.port.read(4)

                    if len(d) == 4 and self.data_enabled:
                        v = ((-1 if d[0] == 1 else 1) * ((d[1] << 8) + d[2])) / 100.0
                        self.callback(time.time() - self.start_t, v)

                    time.sleep(0.01)
                except Exception as e:
                    time.sleep(0.1)
            else:
                time.sleep(0.01)


class TorchHandMonitor:
    def __init__(self, root):
        self.root = root
        self.root.title("Torch Hand 触觉模组实时监视器 - 485/Modbus 版 (b≡0, 动态校准)")
        self.root.geometry("1600x900")

        # ---------- Modbus RTU 参数 ----------
        self.SLAVE_ADDR = 1
        self.FUNC_CODE = 0x04
        self.START_REG = 16
        # REG_COUNT = rows * cols * 2，会在 apply_dimensions / __init__ 里同步
        self.REG_CHUNK = 64
        self.modbus_client = None
        self.modbus_thread = None
        self.high_word_first = True

        # ADC转换参数
        self.REFERENCE_VOLTAGE = 3.3
        self.ADC_MAX_VALUE = 4096

        # 行列配置  ★ 默认 16 行 × 12 列 = 192 通道
        self.num_rows = 16
        self.num_cols = 12
        self.REG_COUNT = self.num_rows * self.num_cols * 2   # 384

        self.running = False
        self.rx_queue = queue.Queue()
        self.frame_count = 0

        # 数据存储
        self.start_time = time.time()

        # 校准模型
        self.calibration = HingeCalibration()
        self.cal_file_path = None

        # ★ ADC 死区阈值（手动输入 X，ADC < X 时置 0）
        self.adc_deadzone_x = 0

        # 当前ADC值存储
        self.current_adc_values = {}
        self.current_force_values = {}

        # 循环检测相关
        self.current_cycle = 0
        self.total_cycles = 0
        self.cycle_data = {}
        self.cycle_history = []
        self.cycle_start_time = None
        self.cycle_active = False
        self.last_coord = None
        self.current_cycle_timestamp = None
        self.current_cycle_end_time = None
        self.current_cycle_adc_values = {}
        self.current_cycle_force_values = {}
        self.current_cycle_gauge_force = 0.0

        # 压力机数据历史
        self.pressure_data_history = []

        # CSV保存相关
        self.csv_filename = None
        self.csv_file = None
        self.csv_writer = None

        # 压力机相关
        self.pressure_thread = None
        self.pressure_port = None
        self.pressure_connected = False

        # 监控状态
        self.monitoring = False

        # 图表数据
        self.plot_times = []
        self.plot_gauge = []
        self.plot_sensor = []
        self.plot_lock = threading.Lock()
        self.current_gauge_force = 0.0
        self.current_sensor_force = 0.0

        # 监控起始时间
        self.monitor_start_time = None

        # 优化相关
        self.opt_worker = None
        self.opt_lock = threading.Lock()
        self.is_optimizing = False

        # 去皮（合力归零）
        self.tare_offset = 0.0
        self.tare_active = False
        self.tare_sample_buf = []
        self.tare_sample_len = 10

        self.setup_ui()
        self.refresh_ports()
        self.root.after(50, self.update_ui)
        self.root.after(100, self.update_plot)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def voltage_to_adc(self, voltage):
        adc_value = (voltage / self.REFERENCE_VOLTAGE) * self.ADC_MAX_VALUE
        return round(adc_value)

    def apply_adc_deadzone(self, adc_value):
        """★ ADC 死区处理：小于阈值 X 时置 0"""
        if self.adc_deadzone_x > 0 and adc_value < self.adc_deadzone_x:
            return 0
        return adc_value

    def setup_ui(self):
        top_frame = ttk.LabelFrame(self.root, text="连接设置 (Modbus RTU / 485)", padding=10)
        top_frame.pack(fill=tk.X, padx=10, pady=5)

        top_frame.grid_columnconfigure(0, weight=1)
        top_frame.grid_columnconfigure(1, weight=1)
        top_frame.grid_columnconfigure(2, weight=1)

        # 传感器
        row1_frame = ttk.Frame(top_frame)
        row1_frame.grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)

        ttk.Label(row1_frame, text="传感器:").pack(side=tk.LEFT, padx=5)
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(row1_frame, textvariable=self.port_var, width=15)
        self.port_combo.pack(side=tk.LEFT, padx=5)

        ttk.Label(row1_frame, text="波特率:").pack(side=tk.LEFT, padx=(8, 2))
        self.baud_var = tk.StringVar(value="115200")
        ttk.Entry(row1_frame, textvariable=self.baud_var, width=10).pack(side=tk.LEFT, padx=2)

        self.high_word_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row1_frame, text="float高字在前",
                        variable=self.high_word_var).pack(side=tk.LEFT, padx=6)

        self.connect_btn = ttk.Button(row1_frame, text="连接", command=self.toggle_connect, width=10)
        self.connect_btn.pack(side=tk.LEFT, padx=10)

        self.status_var = tk.StringVar(value="未连接")
        ttk.Label(row1_frame, textvariable=self.status_var, foreground="red").pack(side=tk.LEFT, padx=5)

        # 压力机
        row2_frame = ttk.Frame(top_frame)
        row2_frame.grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)

        ttk.Label(row2_frame, text="压力机:").pack(side=tk.LEFT, padx=5)
        self.pressure_port_var = tk.StringVar()
        self.pressure_combo = ttk.Combobox(row2_frame, textvariable=self.pressure_port_var, width=15)
        self.pressure_combo.pack(side=tk.LEFT, padx=5)

        self.pressure_btn = ttk.Button(row2_frame, text="连接", command=self.toggle_pressure, width=10)
        self.pressure_btn.pack(side=tk.LEFT, padx=10)

        self.pressure_status_var = tk.StringVar(value="未连接(可选)")
        ttk.Label(row2_frame, textvariable=self.pressure_status_var, foreground="gray").pack(side=tk.LEFT, padx=5)

        # 行列、校准、监控
        row3_frame = ttk.Frame(top_frame)
        row3_frame.grid(row=0, column=1, rowspan=2, sticky=tk.W, padx=20, pady=2)

        ttk.Label(row3_frame, text="行数:").pack(side=tk.LEFT, padx=(0, 2))
        self.rows_var = tk.StringVar(value="16")
        self.rows_entry = ttk.Entry(row3_frame, textvariable=self.rows_var, width=5)
        self.rows_entry.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(row3_frame, text="列数:").pack(side=tk.LEFT, padx=(0, 2))
        self.cols_var = tk.StringVar(value="12")
        self.cols_entry = ttk.Entry(row3_frame, textvariable=self.cols_var, width=5)
        self.cols_entry.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Button(row3_frame, text="应用", command=self.apply_dimensions, width=5).pack(side=tk.LEFT, padx=(0, 15))

        ttk.Label(row3_frame, text="ADC死区X:").pack(side=tk.LEFT, padx=(0, 2))
        self.deadzone_var = tk.StringVar(value="0")
        ttk.Entry(row3_frame, textvariable=self.deadzone_var, width=6).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(row3_frame, text="设置", command=self.apply_deadzone, width=5).pack(side=tk.LEFT, padx=(0, 15))

        ttk.Label(row3_frame, text="校准文件:").pack(side=tk.LEFT, padx=5)
        self.cal_path_var = tk.StringVar(value="未加载")
        ttk.Label(row3_frame, textvariable=self.cal_path_var, foreground="orange").pack(side=tk.LEFT, padx=5)
        ttk.Button(row3_frame, text="加载校准", command=self.load_calibration).pack(side=tk.LEFT, padx=5)

        self.channel_info_var = tk.StringVar(
            value=f"通道数: {self.num_rows * self.num_cols} (未加载校准)"
        )
        ttk.Label(row3_frame, textvariable=self.channel_info_var, foreground="blue").pack(side=tk.LEFT, padx=10)

        button_frame = ttk.Frame(top_frame)
        button_frame.grid(row=0, column=2, rowspan=2, sticky=tk.E, padx=5, pady=2)

        self.monitor_btn = ttk.Button(button_frame, text="▶ 开始监控", command=self.toggle_monitoring, width=12)
        self.monitor_btn.pack(side=tk.LEFT, padx=5)
        self.monitor_btn.config(state=tk.DISABLED)

        ttk.Button(button_frame, text="刷新串口", command=self.refresh_ports).pack(side=tk.LEFT, padx=5)

        # 主区域
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        left_frame = ttk.LabelFrame(main_frame, text="Modbus 实时数据", padding=5)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        columns = ("序号", "时间", "来源", "寄存器", "解析结果", "循环")
        self.tree = ttk.Treeview(left_frame, columns=columns, show="headings", height=15)

        self.tree.heading("序号", text="序号")
        self.tree.heading("时间", text="时间")
        self.tree.heading("来源", text="来源")
        self.tree.heading("寄存器", text="寄存器")
        self.tree.heading("解析结果", text="解析结果(通道 坐标 ADC 力值)")
        self.tree.heading("循环", text="循环")

        self.tree.column("序号", width=50, anchor=tk.CENTER)
        self.tree.column("时间", width=70, anchor=tk.CENTER)
        self.tree.column("来源", width=80, anchor=tk.CENTER)
        self.tree.column("寄存器", width=140, anchor=tk.W)
        self.tree.column("解析结果", width=420, anchor=tk.W)
        self.tree.column("循环", width=50, anchor=tk.CENTER)

        tree_scroll = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        right_frame = ttk.Frame(main_frame, width=620)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(5, 0))
        right_frame.pack_propagate(False)

        cycle_frame = ttk.LabelFrame(right_frame, text="循环信息", padding=5)
        cycle_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(cycle_frame, text="当前循环:").grid(row=0, column=0, padx=5, pady=2)
        self.cycle_var = tk.StringVar(value="0")
        ttk.Label(cycle_frame, textvariable=self.cycle_var, foreground="green").grid(row=0, column=1, padx=5)

        ttk.Label(cycle_frame, text="循环时间:").grid(row=0, column=2, padx=5, pady=2)
        self.cycle_time_var = tk.StringVar(value="0.000s")
        ttk.Label(cycle_frame, textvariable=self.cycle_time_var, foreground="blue").grid(row=0, column=3, padx=5)

        force_frame = ttk.LabelFrame(right_frame, text="力值对比", padding=5)
        force_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(force_frame, text="压力机力值:").grid(row=0, column=0, padx=5, pady=2, sticky=tk.W)
        self.gauge_force_var = tk.StringVar(value="未连接")
        ttk.Label(force_frame, textvariable=self.gauge_force_var, foreground="red",
                  font=("Arial", 12, "bold")).grid(row=0, column=1, padx=5, pady=2)

        ttk.Label(force_frame, text="传感器力值:").grid(row=1, column=0, padx=5, pady=2, sticky=tk.W)
        self.total_force_var = tk.StringVar(value="0.000000 N")
        ttk.Label(force_frame, textvariable=self.total_force_var, foreground="blue",
                  font=("Arial", 12, "bold")).grid(row=1, column=1, padx=5, pady=2)

        # ============================================================
        # ★★★ 动态校准面板 ★★★
        # ============================================================
        dyn_frame = ttk.LabelFrame(right_frame, text="动态校准 (砝码标定, b≡0)", padding=5)
        dyn_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(dyn_frame, text="砝码力值(N):").grid(row=0, column=0, padx=5, pady=2, sticky=tk.W)
        self.dyn_force_var = tk.StringVar(value="0.0")
        ttk.Entry(dyn_frame, textvariable=self.dyn_force_var, width=10).grid(row=0, column=1, padx=5, pady=2)

        ttk.Label(dyn_frame, text="采样帧数:").grid(row=0, column=2, padx=5, pady=2, sticky=tk.W)
        self.dyn_frames_var = tk.StringVar(value="20")
        ttk.Entry(dyn_frame, textvariable=self.dyn_frames_var, width=6).grid(row=0, column=3, padx=5, pady=2)

        self.dyn_mode_var = tk.StringVar(value="segment")
        ttk.Radiobutton(dyn_frame, text="只修主响应段(推荐)", variable=self.dyn_mode_var,
                        value="segment").grid(row=1, column=0, padx=5, sticky=tk.W)
        ttk.Radiobutton(dyn_frame, text="按段贡献分配", variable=self.dyn_mode_var,
                        value="distribute").grid(row=1, column=1, padx=5, sticky=tk.W)
        ttk.Radiobutton(dyn_frame, text="全局缩放(不推荐)", variable=self.dyn_mode_var,
                        value="global").grid(row=1, column=2, padx=5, sticky=tk.W)

        self.dyn_cal_btn = ttk.Button(dyn_frame, text="🎯 执行动态校准",
                                      command=self.do_dynamic_calibration,
                                      state=tk.DISABLED)
        self.dyn_cal_btn.grid(row=0, column=4, rowspan=2, padx=10, pady=2)

        self.dyn_status_var = tk.StringVar(value="等待执行")
        ttk.Label(dyn_frame, textvariable=self.dyn_status_var,
                  foreground="purple", wraplength=380, justify=tk.LEFT
                  ).grid(row=2, column=0, columnspan=5, padx=5, pady=2, sticky=tk.W)

        chart_frame = ttk.LabelFrame(right_frame, text="实时力值对比图", padding=5)
        chart_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("时间(s)")
        self.ax.set_ylabel("力(N)")
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(0, 100)
        self.ax.set_title("等待开始监控...")

        self.line_gauge, = self.ax.plot([], [], 'r-', linewidth=2, label="压力机力值")
        self.line_sensor, = self.ax.plot([], [], 'b-', linewidth=2, label="传感器力值")
        self.ax.legend(loc='upper left')

        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 底部
        bottom_frame = ttk.Frame(self.root, padding=10)
        bottom_frame.pack(fill=tk.X, padx=10, pady=5)

        stats_frame = ttk.Frame(bottom_frame)
        stats_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(stats_frame, text="总帧数:").pack(side=tk.LEFT, padx=5)
        self.count_var = tk.StringVar(value="0")
        ttk.Label(stats_frame, textvariable=self.count_var, foreground="blue").pack(side=tk.LEFT, padx=5)

        ttk.Label(stats_frame, text="总循环:").pack(side=tk.LEFT, padx=15)
        self.total_cycles_var = tk.StringVar(value="0")
        ttk.Label(stats_frame, textvariable=self.total_cycles_var, foreground="green").pack(side=tk.LEFT, padx=5)

        opt_frame = ttk.LabelFrame(bottom_frame, text="模型优化 (b≡0)", padding=5)
        opt_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(opt_frame, text="迭代:").pack(side=tk.LEFT, padx=5)
        self.epochs_var = tk.StringVar(value="5000")
        ttk.Entry(opt_frame, textvariable=self.epochs_var, width=8).pack(side=tk.LEFT, padx=2)

        ttk.Label(opt_frame, text="学习率:").pack(side=tk.LEFT, padx=5)
        self.lr_var = tk.StringVar(value="0.03")
        ttk.Entry(opt_frame, textvariable=self.lr_var, width=8).pack(side=tk.LEFT, padx=2)

        ttk.Label(opt_frame, text="正则:").pack(side=tk.LEFT, padx=5)
        self.reg_var = tk.StringVar(value="0.000001")
        ttk.Entry(opt_frame, textvariable=self.reg_var, width=10).pack(side=tk.LEFT, padx=2)

        self.optimize_btn = ttk.Button(opt_frame, text="🤖 开始优化", command=self.start_optimization)
        self.optimize_btn.pack(side=tk.LEFT, padx=10)
        self.optimize_btn.config(state=tk.DISABLED)

        self.optimize_csv_btn = ttk.Button(opt_frame, text="📂 导入CSV优化",
                                           command=self.start_optimization_from_csv)
        self.optimize_csv_btn.pack(side=tk.LEFT, padx=5)
        self.optimize_csv_btn.config(state=tk.DISABLED)

        self.opt_progress = ttk.Progressbar(opt_frame, length=200, mode='determinate')
        self.opt_progress.pack(side=tk.LEFT, padx=10)

        btn_frame = ttk.Frame(bottom_frame)
        btn_frame.pack(fill=tk.X)

        self.save_csv_btn = ttk.Button(btn_frame, text="保存CSV", command=self.save_to_csv, state=tk.DISABLED)
        self.save_csv_btn.pack(side=tk.LEFT, padx=5)

        self.save_cal_btn = ttk.Button(btn_frame, text="保存校准", command=self.save_calibration, state=tk.DISABLED)
        self.save_cal_btn.pack(side=tk.LEFT, padx=5)

        self.record_btn = ttk.Button(btn_frame, text="开始记录", command=self.toggle_recording)
        self.record_btn.pack(side=tk.LEFT, padx=5)

        self.recording_var = tk.StringVar(value="未记录")
        ttk.Label(btn_frame, textvariable=self.recording_var, foreground="red").pack(side=tk.LEFT, padx=5)

        self.export_train_btn = ttk.Button(btn_frame, text="导出训练数据",
                                           command=self.export_training_data)
        self.export_train_btn.pack(side=tk.LEFT, padx=5)

        self.append_csv_btn = ttk.Button(btn_frame, text="追加CSV样本",
                                         command=self.append_training_data_from_csv)
        self.append_csv_btn.pack(side=tk.LEFT, padx=5)

        self.tare_btn = ttk.Button(btn_frame, text="去皮", command=self.do_tare, state=tk.DISABLED)
        self.tare_btn.pack(side=tk.LEFT, padx=5)

        self.tare_clear_btn = ttk.Button(btn_frame, text="清除去皮",
                                         command=self.clear_tare, state=tk.DISABLED)
        self.tare_clear_btn.pack(side=tk.LEFT, padx=5)

        self.tare_status_var = tk.StringVar(value="去皮: 未去皮")
        ttk.Label(btn_frame, textvariable=self.tare_status_var,
                  foreground="purple").pack(side=tk.LEFT, padx=5)

        ttk.Button(btn_frame, text="清空显示", command=self.clear_display).pack(side=tk.LEFT, padx=20)

    # ============================================================
    # ★★★ 动态校准执行逻辑 ★★★
    # ============================================================
    def do_dynamic_calibration(self):
        """动态校准：放砝码 → 采集N帧ADC平均 → 分段修正斜率使合力≈输入F（b≡0）"""
        if not self.calibration.loaded:
            messagebox.showwarning("警告", "请先加载校准文件")
            return
        if not self.monitoring:
            messagebox.showwarning("警告", "请先开始监控（确保 ADC 数据在实时更新）")
            return

        try:
            target_force = float(self.dyn_force_var.get())
            n_frames = int(self.dyn_frames_var.get())
            if target_force <= 0:
                raise ValueError("砝码力值必须为正数")
            if n_frames < 1 or n_frames > 200:
                raise ValueError("采样帧数应在 1~200 之间")
        except ValueError as e:
            messagebox.showerror("错误", f"输入无效: {e}")
            return

        # ---------- 采集 N 帧 ADC 并平均 ----------
        samples = []
        collected = 0
        t0 = time.time()
        while collected < n_frames and time.time() - t0 < 10.0:
            if self.current_adc_values:
                snapshot = [self.current_adc_values.get((r, c), 0)
                            for r in range(self.num_rows)
                            for c in range(self.num_cols)]
                samples.append(snapshot)
                collected += 1
            time.sleep(0.05)

        if collected == 0:
            messagebox.showerror("错误", "未采集到 ADC 数据，请确认传感器连接正常")
            return

        adc_avg = np.mean(np.array(samples, dtype=float), axis=0)
        print(f"[动态校准] 采集 {collected} 帧, ADC均值前5: {adc_avg[:5]}")

        # ---------- 执行校准 ----------
        mode = self.dyn_mode_var.get()
        if mode == "segment":
            ok, msg, f_before, f_after = self.calibration.dynamic_calibrate_segment(
                adc_avg, target_force)
        elif mode == "distribute":
            ok, msg, f_before, f_after = self.calibration.dynamic_calibrate_by_segment_distribution(
                adc_avg, target_force)
        else:
            ok, msg, f_before, f_after = self.calibration.dynamic_calibrate_scale(
                adc_avg, target_force)

        if not ok:
            self.dyn_status_var.set(f"✗ 失败: {msg}")
            messagebox.showerror("动态校准失败", msg)
            return

        self.dyn_status_var.set(
            f"✓ 目标={target_force:.3f}N, 前={f_before:.3f}N, 后={f_after:.3f}N")
        print(f"[动态校准] {msg}")
        print(f"[动态校准] F_target={target_force:.4f}, "
              f"F_before={f_before:.4f}, F_after={f_after:.4f}")

        messagebox.showinfo("动态校准完成",
                            f"模式: {mode} (b≡0)\n"
                            f"目标力值: {target_force:.4f} N\n"
                            f"校准前: {f_before:.4f} N\n"
                            f"校准后: {f_after:.4f} N\n"
                            f"误差: {abs(f_after - target_force):.4f} N\n\n"
                            f"{msg}\n\n"
                            f"提示：满意后请点击\"保存校准\"持久化参数。")

    # ---------------- 去皮 ----------------
    def do_tare(self):
        if not self.calibration.loaded:
            messagebox.showwarning("警告", "请先加载校准文件")
            return

        self.tare_sample_buf.append(self.current_sensor_force)
        if len(self.tare_sample_buf) > self.tare_sample_len:
            self.tare_sample_buf.pop(0)

        avg = float(np.mean(self.tare_sample_buf))
        self.tare_offset = avg
        self.tare_active = True
        self.tare_sample_buf.clear()

        self.tare_status_var.set(f"去皮: 已去皮 (偏置={avg:.4f} N)")
        self.tare_clear_btn.config(state=tk.NORMAL)
        print(f"已去皮, 合力偏置 = {avg:.6f} N")

    def clear_tare(self):
        self.tare_offset = 0.0
        self.tare_active = False
        self.tare_sample_buf.clear()
        self.tare_status_var.set("去皮: 未去皮")
        print("已清除去皮")

    # ---------------- 原有逻辑 ----------------
    def apply_dimensions(self):
        try:
            rows = int(self.rows_var.get())
            cols = int(self.cols_var.get())
            if rows <= 0 or cols <= 0:
                raise ValueError("行列数必须为正数")
            if rows > 16 or cols > 16:
                raise ValueError("行列数不能超过16")

            self.num_rows = rows
            self.num_cols = cols
            total_channels = rows * cols
            # ★ 同步寄存器数量
            self.REG_COUNT = total_channels * 2

            self.channel_info_var.set(f"通道数: {total_channels} (未加载校准)")
            messagebox.showinfo("成功",
                                f"已设置: {rows}行 × {cols}列 = {total_channels}通道\n"
                                f"寄存器数: {self.REG_COUNT}")
            self.check_connection_status()

        except ValueError as e:
            messagebox.showerror("错误", f"输入无效: {str(e)}")

    def apply_deadzone(self):
        """★ 应用手动输入的 ADC 死区阈值"""
        try:
            x = int(self.deadzone_var.get())
            if x < 0:
                raise ValueError("死区阈值不能为负数")
            if x > self.ADC_MAX_VALUE:
                raise ValueError(f"死区阈值不能超过 {self.ADC_MAX_VALUE}")

            self.adc_deadzone_x = x

            if x == 0:
                messagebox.showinfo("成功", "已关闭 ADC 死区（X=0）")
            else:
                messagebox.showinfo("成功", f"已设置 ADC 死区：ADC < {x} 时置 0")

            print(f"ADC 死区阈值 X = {x}")

        except ValueError as e:
            messagebox.showerror("错误", f"输入无效: {str(e)}")

    def get_channel_number(self, row, col):
        return row * self.num_cols + col + 1

    def _drain_rx_queue(self):
        try:
            while True:
                self.rx_queue.get_nowait()
        except queue.Empty:
            pass

    def _reset_cycle_state(self):
        self.cycle_active = False
        self.cycle_data = {}
        self.cycle_start_time = None
        self.current_cycle_timestamp = None
        self.current_cycle_end_time = None
        self.current_cycle_adc_values = {}
        self.current_cycle_force_values = {}
        self.current_cycle_gauge_force = 0.0

    def toggle_monitoring(self):
        if not self.monitoring:
            if not self.running:
                messagebox.showwarning("警告", "请先连接传感器")
                return
            # ★ 压力机改为可选，不再强制检查
            if not self.calibration.loaded:
                messagebox.showwarning("警告", "请先加载校准文件")
                return

            expected_channels = self.num_rows * self.num_cols
            if self.calibration.num_channels != expected_channels:
                messagebox.showwarning("警告",
                                       f"校准文件通道数({self.calibration.num_channels})与设置不匹配({expected_channels})")
                return

            self.monitoring = True
            self.monitor_start_time = time.time()

            self._drain_rx_queue()
            self._reset_cycle_state()
            self.current_sensor_force = 0.0
            self.current_gauge_force = 0.0

            with self.plot_lock:
                self.plot_times.clear()
                self.plot_gauge.clear()
                self.plot_sensor.clear()

            self.clear_display()

            # ★ 只有压力机已连接时才启用其数据
            if self.pressure_thread:
                self.pressure_thread.set_data_enabled(True)

            self.monitor_btn.config(text="⏸ 停止监控")
            if self.pressure_connected:
                self.ax.set_title("实时监控中...")
            else:
                self.ax.set_title("实时监控中... (仅传感器模式)")
            print("开始实时监控" + ("（仅传感器模式）" if not self.pressure_connected else ""))
            self.check_connection_status()
        else:
            self.monitoring = False

            if self.pressure_thread:
                self.pressure_thread.set_data_enabled(False)

            self.monitor_btn.config(text="▶ 开始监控")
            self.ax.set_title("监控已停止")

            self._drain_rx_queue()
            self._reset_cycle_state()

            if self.csv_file:
                self.stop_recording()

            print("停止实时监控")
            self.check_connection_status()

    def check_connection_status(self):
        expected_channels = self.num_rows * self.num_cols
        # ★ 只要传感器 + 校准文件 OK 就可以开始监控，压力机可选
        if (self.running and self.calibration.loaded
                and self.calibration.num_channels == expected_channels):
            self.monitor_btn.config(state=tk.NORMAL)
        else:
            self.monitor_btn.config(state=tk.DISABLED)

        if self.calibration.loaded and len(self.cycle_history) >= 10:
            self.optimize_btn.config(state=tk.NORMAL)
        else:
            self.optimize_btn.config(state=tk.DISABLED)

        if self.calibration.loaded:
            self.optimize_csv_btn.config(state=tk.NORMAL)
            self.save_cal_btn.config(state=tk.NORMAL)
        else:
            self.optimize_csv_btn.config(state=tk.DISABLED)

        can_tare = self.calibration.loaded and self.monitoring
        self.tare_btn.config(state=tk.NORMAL if can_tare else tk.DISABLED)
        self.tare_clear_btn.config(state=tk.NORMAL if self.tare_active else tk.DISABLED)

        # ★ 动态校准按钮
        can_dyn = self.calibration.loaded and self.monitoring
        self.dyn_cal_btn.config(state=tk.NORMAL if can_dyn else tk.DISABLED)

    def toggle_pressure(self):
        if not self.pressure_connected:
            port = self.pressure_port_var.get()
            if not port:
                messagebox.showerror("错误", "请选择压力机COM口")
                return

            self.pressure_thread = PressureThread(self.on_pressure_data)
            if self.pressure_thread.connect(port):
                self.pressure_connected = True
                self.pressure_btn.config(text="断开")
                self.pressure_status_var.set(f"已连接")
                self.check_connection_status()
        else:
            if self.pressure_thread:
                self.pressure_thread.set_data_enabled(False)
                self.pressure_thread.disconnect()
                self.pressure_thread = None

            self.pressure_connected = False
            self.pressure_btn.config(text="连接")
            self.pressure_status_var.set("未连接(可选)")
            self.gauge_force_var.set("未连接")
            self.check_connection_status()

    def on_pressure_data(self, timestamp, force):
        if not self.monitoring:
            return

        self.current_gauge_force = force
        self.gauge_force_var.set(f"{force:.6f} N")

        relative_time = time.time() - self.monitor_start_time
        self.pressure_data_history.append((relative_time, force))

        if len(self.pressure_data_history) > 10000:
            self.pressure_data_history = self.pressure_data_history[-10000:]

        if self.cycle_active:
            self.current_cycle_gauge_force = force

        with self.plot_lock:
            self.plot_times.append(relative_time)
            self.plot_gauge.append(force)
            self.plot_sensor.append(self.current_sensor_force)

            if len(self.plot_times) > 1000:
                self.plot_times = self.plot_times[-1000:]
                self.plot_gauge = self.plot_gauge[-1000:]
                self.plot_sensor = self.plot_sensor[-1000:]

    def find_pressure_at_time(self, target_time):
        if not self.pressure_data_history:
            return 0.0

        closest_force = self.pressure_data_history[0][1]
        min_time_diff = float('inf')

        for t, force in self.pressure_data_history:
            time_diff = abs(t - target_time)
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                closest_force = force

        return closest_force

    def update_plot(self):
        try:
            if self.monitoring:
                with self.plot_lock:
                    if len(self.plot_times) > 0:
                        self.ax.clear()
                        self.ax.set_xlabel("时间(s)")
                        self.ax.set_ylabel("力(N)")
                        self.ax.grid(True, alpha=0.3)
                        if self.pressure_connected:
                            self.ax.set_title("实时监控中...")
                        else:
                            self.ax.set_title("实时监控中... (仅传感器模式)")

                        # ★ 压力机未连接时不画其曲线
                        if self.pressure_connected:
                            self.ax.plot(self.plot_times, self.plot_gauge, 'r-',
                                         linewidth=2, label="压力机力值")
                        self.ax.plot(self.plot_times, self.plot_sensor, 'b-',
                                     linewidth=2, label="传感器力值")
                        self.ax.legend(loc='upper left')

                        if self.plot_times:
                            self.ax.set_xlim(max(0, self.plot_times[-1] - 10), self.plot_times[-1])

                        all_values = list(self.plot_sensor)
                        if self.pressure_connected:
                            all_values += list(self.plot_gauge)
                        if all_values:
                            ymin = min(all_values)
                            ymax = max(all_values)
                            if ymax > ymin:
                                pad = (ymax - ymin) * 0.1
                                self.ax.set_ylim(ymin - pad, ymax + pad)

                        self.canvas.draw_idle()
        except Exception as e:
            print(f"图表更新错误: {e}")

        self.root.after(100, self.update_plot)

    def load_calibration(self):
        file_path = filedialog.askopenfilename(
            title="选择校准文件",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )

        if not file_path:
            return

        ok, msg = self.calibration.load(file_path)
        if ok:
            self.cal_file_path = file_path
            self.cal_path_var.set(os.path.basename(file_path))

            expected_channels = self.num_rows * self.num_cols
            if self.calibration.num_channels == expected_channels:
                self.channel_info_var.set(f"通道数: {self.calibration.num_channels} ✓ (b≡0)")
            else:
                self.channel_info_var.set(f"通道数: {self.calibration.num_channels} (不匹配! 应为{expected_channels})")

            messagebox.showinfo("成功", f"校准文件加载成功: {msg}")
            self.check_connection_status()
        else:
            self.cal_path_var.set("加载失败")
            self.channel_info_var.set("通道数: 加载失败")
            messagebox.showerror("错误", f"校准文件加载失败: {msg}")

    def save_calibration(self):
        """保存校准参数到CSV文件（若已加载原文件则以其为模板）"""
        if not self.calibration.loaded:
            messagebox.showwarning("警告", "请先加载校准文件")
            return

        file_path = filedialog.asksaveasfilename(
            title="保存校准文件",
            defaultextension=".csv",
            filetypes=[("CSV文件", "*.csv")]
        )

        if not file_path:
            return

        template = getattr(self, 'cal_file_path', None)
        ok, msg = self.calibration.save(file_path, template_path=template)
        if ok:
            messagebox.showinfo("成功", f"校准参数已保存: {msg}")
        else:
            messagebox.showerror("错误", f"保存失败: {msg}")

    def refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo['values'] = ports
        self.pressure_combo['values'] = ports
        if ports:
            if not self.port_var.get():
                self.port_var.set(ports[0])
            if not self.pressure_port_var.get():
                self.pressure_port_var.set(ports[0])

    def toggle_connect(self):
        if self.running:
            self.disconnect()
        else:
            self.connect()

    # ============================================================
    # ★★★ Modbus 连接 / 断开 ★★★
    # ============================================================
    def connect(self):
        port = self.port_var.get()
        if not port:
            messagebox.showerror("错误", "请选择COM口")
            return

        try:
            baud = int(self.baud_var.get())
        except ValueError:
            messagebox.showerror("错误", "波特率无效")
            return

        self.high_word_first = self.high_word_var.get()

        try:
            self.modbus_client = ModbusSerialClient(
                port=port,
                baudrate=baud,
                bytesize=8,
                parity='N',
                stopbits=1,
                timeout=1.0,
            )
            if not self.modbus_client.connect():
                raise RuntimeError(f"无法打开串口 {port}")

            self.running = True
            self.start_time = time.time()
            self.connect_btn.config(text="断开")
            self.status_var.set("已连接")
            self.check_connection_status()

            self.modbus_thread = threading.Thread(
                target=self.modbus_loop, daemon=True)
            self.modbus_thread.start()

            print(f"Modbus 已连接: {port} @ {baud}, 从站={self.SLAVE_ADDR}, "
                  f"起始寄存器={self.START_REG}, 数量={self.REG_COUNT}")

        except Exception as e:
            self.modbus_client = None
            messagebox.showerror("连接失败", str(e))

    def disconnect(self):
        self.running = False
        if self.modbus_thread:
            self.modbus_thread.join(timeout=1.0)
            self.modbus_thread = None
        if self.modbus_client:
            try:
                self.modbus_client.close()
            except Exception:
                pass
            self.modbus_client = None

        self.connect_btn.config(text="连接")
        self.status_var.set("未连接")
        self.check_connection_status()

        if self.monitoring:
            self.toggle_monitoring()
        if self.csv_file:
            self.stop_recording()

    # ============================================================
    # ★★★ Modbus 轮询线程 & 解析 ★★★
    # ============================================================
    @staticmethod
    def regs_to_float32(regs, high_word_first=True):
        out = []
        if len(regs) % 2 != 0:
            return out
        for i in range(0, len(regs), 2):
            a, b = regs[i], regs[i + 1]
            hi, lo = (a, b) if high_word_first else (b, a)
            bits = (hi << 16) | lo
            out.append(struct.unpack('>f', struct.pack('>I', bits))[0])
        return out

    def _read_all_regs(self):
        """分块读取全部寄存器，返回 list[int] 或 None"""
        all_regs = []
        addr = self.START_REG
        remain = self.REG_COUNT
        while remain > 0:
            n = min(self.REG_CHUNK, remain)
            if n % 2 != 0:
                n -= 1
                if n <= 0:
                    n = 2
            try:
                rr = self.modbus_client.read_input_registers(
                    address=addr, count=n, slave=self.SLAVE_ADDR)
            except Exception as e:
                print(f"读寄存器异常: {e}")
                return None
            if rr.isError():
                print(f"读寄存器失败 addr={addr}: {rr}")
                return None
            all_regs.extend(rr.registers)
            addr += n
            remain -= n
        return all_regs

    def modbus_loop(self):
        """后台线程：轮询 Modbus，把每帧结果转成 results 列表送入队列"""
        interval = 0.05  # 20 Hz
        while self.running and self.modbus_client:
            regs = self._read_all_regs()
            if regs is None or len(regs) < self.REG_COUNT:
                time.sleep(0.2)
                continue

            floats = self.regs_to_float32(regs, self.high_word_first)
            expected = self.num_rows * self.num_cols
            if len(floats) < expected:
                time.sleep(0.2)
                continue

            floats = floats[:expected]

            results = []
            for r in range(self.num_rows):
                for c in range(self.num_cols):
                    v = floats[r * self.num_cols + c]
                    adc = int(round((v / self.REFERENCE_VOLTAGE) * self.ADC_MAX_VALUE))
                    adc = max(0, min(self.ADC_MAX_VALUE, adc))
                    adc = self.apply_adc_deadzone(adc)
                    results.append({
                        'row': r,
                        'col': c,
                        'channel': self.get_channel_number(r, c),
                        'voltage': v,
                        'adc': adc,
                    })

            self.rx_queue.put(("modbus", results))
            time.sleep(interval)

    def parse_torch_data(self, data):
        """（保留兼容旧代码，Modbus 版不再调用）"""
        if len(data) != 8:
            return None

        hex_bytes = [f"{b:02X}" for b in data]
        binary_str = ''.join(format(int(h, 16), '08b') for h in hex_bytes[::-1])

        if len(binary_str) != 64:
            return None

        results = []
        for seg in [binary_str[0:21], binary_str[21:42], binary_str[42:63]]:
            row = int(seg[0:4], 2)
            col = int(seg[4:8], 2)
            int_part = int(seg[8:10], 2)
            frac_part = sum(2 ** (-(i + 1)) for i, bit in enumerate(seg[10:21]) if bit == '1')
            voltage = int_part + frac_part
            adc_value = self.voltage_to_adc(voltage)
            adc_value = self.apply_adc_deadzone(adc_value)
            channel = self.get_channel_number(row, col)
            results.append({
                'row': row,
                'col': col,
                'channel': channel,
                'voltage': voltage,
                'adc': adc_value
            })

        return results

    def update_force_display(self, results):
        if not self.calibration.loaded:
            return

        for seg in results:
            coord = (seg['row'], seg['col'])
            channel_index = seg['channel'] - 1
            self.current_adc_values[coord] = seg['adc']

            if channel_index < self.calibration.num_channels:
                force = self.calibration.calc(channel_index, seg['adc'])
                self.current_force_values[coord] = force

        if len(self.current_force_values) > 0:
            total_force = sum(self.current_force_values.values())
            if self.tare_active:
                total_force = max(0.0, total_force - self.tare_offset)
            self.current_sensor_force = total_force
            self.total_force_var.set(f"{total_force:.6f} N")

    def detect_cycle(self, coord_key, value, adc_value, timestamp, channel=None):
        display_coord = coord_key
        if channel is not None:
            display_coord = f"CH{channel} {coord_key}"

        is_zero_zero = (coord_key == "(0, 0)")

        if is_zero_zero:
            if not self.cycle_active:
                self.cycle_active = True
                self.current_cycle = 1
                self.cycle_start_time = timestamp
                self.current_cycle_timestamp = timestamp
                self.current_cycle_end_time = timestamp
                self.current_cycle_adc_values = {}
                self.current_cycle_force_values = {}
                self.current_cycle_gauge_force = self.current_gauge_force
                self.cycle_data = {}
                self.cycle_data[display_coord] = {'voltage': value, 'adc': adc_value, 'time': timestamp,
                                                  'channel': channel}
                self.cycle_var.set(str(self.current_cycle))
            else:
                self.current_cycle_end_time = timestamp
                cycle_duration = timestamp - self.cycle_start_time if self.cycle_start_time else 0
                cycle_points = len(self.cycle_data)

                mid_timestamp = (self.current_cycle_timestamp + self.current_cycle_end_time) / 2
                mid_pressure_force = self.find_pressure_at_time(mid_timestamp)

                cycle_record = {
                    'cycle_number': self.current_cycle,
                    'duration': cycle_duration,
                    'points': cycle_points,
                    'data': self.cycle_data.copy(),
                    'timestamp': timestamp,
                    'cycle_timestamp': mid_timestamp,
                    'adc_values': self.current_cycle_adc_values.copy(),
                    'force_values': self.current_cycle_force_values.copy(),
                    'gauge_force': mid_pressure_force
                }
                self.cycle_history.append(cycle_record)

                if self.csv_writer:
                    self.write_cycle_to_csv(cycle_record)

                self.cycle_time_var.set(f"{cycle_duration:.3f}s")
                self.total_cycles += 1
                self.total_cycles_var.set(str(self.total_cycles))

                self.current_cycle += 1
                self.cycle_start_time = timestamp
                self.current_cycle_timestamp = timestamp
                self.current_cycle_end_time = timestamp
                self.current_cycle_adc_values = {}
                self.current_cycle_force_values = {}
                self.current_cycle_gauge_force = self.current_gauge_force
                self.cycle_data = {}
                self.cycle_data[display_coord] = {'voltage': value, 'adc': adc_value, 'time': timestamp,
                                                  'channel': channel}
                self.cycle_var.set(str(self.current_cycle))
        else:
            if self.cycle_active:
                self.cycle_data[display_coord] = {'voltage': value, 'adc': adc_value, 'time': timestamp,
                                                  'channel': channel}

                if '(' in coord_key and ')' in coord_key:
                    coord_str = coord_key.split('(')[1].split(')')[0]
                    row_col = tuple(map(int, coord_str.split(',')))
                    self.current_cycle_adc_values[row_col] = adc_value

                    if self.calibration.loaded and channel is not None:
                        channel_index = channel - 1
                        if channel_index < self.calibration.num_channels:
                            force_value = self.calibration.calc(channel_index, adc_value)
                            self.current_cycle_force_values[row_col] = force_value

                self.current_cycle_end_time = timestamp

        if len(self.cycle_history) >= 10 and self.calibration.loaded:
            self.optimize_btn.config(state=tk.NORMAL)

        return is_zero_zero

    def write_cycle_to_csv(self, cycle_record):
        if not self.csv_writer:
            return

        try:
            row_data = [f"{cycle_record['cycle_timestamp']:.3f}",
                        f"{cycle_record['gauge_force']:.6f}"]

            for row in range(self.num_rows):
                for col in range(self.num_cols):
                    adc_val = cycle_record['adc_values'].get((row, col), '')
                    row_data.append(adc_val)

            total_force = 0.0
            for row in range(self.num_rows):
                for col in range(self.num_cols):
                    force_val = cycle_record['force_values'].get((row, col), '')
                    if force_val != '':
                        total_force += force_val
                    row_data.append(f"{force_val:.6f}" if force_val != '' else '')

            if self.tare_active:
                total_force = max(0.0, total_force - self.tare_offset)

            row_data.append(f"{total_force:.6f}")

            self.csv_writer.writerow(row_data)
            self.csv_file.flush()

        except Exception as e:
            print(f"写入CSV错误: {e}")

    def toggle_recording(self):
        if self.csv_file:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        if not self.monitoring:
            messagebox.showwarning("警告", "请先开始监控")
            return

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.csv_filename = f"torch_hand_data_{timestamp}.csv"

            self.csv_file = open(self.csv_filename, 'w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_file)

            header = ['时间戳', '压力机力值']

            for row in range(self.num_rows):
                for col in range(self.num_cols):
                    header.append(f'ADC({row},{col})')

            for row in range(self.num_rows):
                for col in range(self.num_cols):
                    header.append(f'F({row},{col})')

            header.append('总力值')

            self.csv_writer.writerow(header)

            self.record_btn.config(text="停止记录")
            self.recording_var.set(f"记录中: {self.csv_filename}")
            self.save_csv_btn.config(state=tk.NORMAL)

            print(f"开始记录数据到 {self.csv_filename}")

        except Exception as e:
            messagebox.showerror("错误", f"无法创建CSV文件: {str(e)}")

    def stop_recording(self):
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

            self.record_btn.config(text="开始记录")
            self.recording_var.set("已停止记录")

            print(f"数据已保存到 {self.csv_filename}")

    def save_to_csv(self):
        if not self.cycle_history:
            messagebox.showwarning("警告", "没有可保存的循环数据")
            return

        try:
            filename = f"cycle_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)

                header = ['时间戳', '压力机力值']

                for row in range(self.num_rows):
                    for col in range(self.num_cols):
                        header.append(f'ADC({row},{col})')

                for row in range(self.num_rows):
                    for col in range(self.num_cols):
                        header.append(f'F({row},{col})')

                header.append('总力值')

                writer.writerow(header)

                for cycle in self.cycle_history:
                    row_data = [f"{cycle['cycle_timestamp']:.3f}",
                                f"{cycle['gauge_force']:.6f}"]

                    for row in range(self.num_rows):
                        for col in range(self.num_cols):
                            adc_val = cycle['adc_values'].get((row, col), '')
                            row_data.append(adc_val)

                    total_force = 0.0
                    for row in range(self.num_rows):
                        for col in range(self.num_cols):
                            force_val = cycle['force_values'].get((row, col), '')
                            if force_val != '':
                                total_force += force_val
                            row_data.append(f"{force_val:.6f}" if force_val != '' else '')

                    if self.tare_active:
                        total_force = max(0.0, total_force - self.tare_offset)

                    row_data.append(f"{total_force:.6f}")

                    writer.writerow(row_data)

            messagebox.showinfo("成功", f"循环数据已保存到 {filename}")

        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {str(e)}")

    # ---------------- 训练数据导入/导出 ----------------
    def export_training_data(self):
        if len(self.cycle_history) < 1:
            messagebox.showwarning("警告", "没有可导出的循环数据")
            return

        try:
            default_name = f"training_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            file_path = filedialog.asksaveasfilename(
                title="导出训练数据",
                initialfile=default_name,
                defaultextension=".csv",
                filetypes=[("CSV文件", "*.csv")]
            )
            if not file_path:
                return

            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)

                header = ['force']
                for r in range(self.num_rows):
                    for c in range(self.num_cols):
                        header.append(f'ADC({r},{c})')
                writer.writerow(header)

                for cyc in self.cycle_history:
                    adcs = [cyc['adc_values'].get((r, c), 0)
                            for r in range(self.num_rows)
                            for c in range(self.num_cols)]
                    writer.writerow([f"{cyc['gauge_force']:.6f}"] + adcs)

            messagebox.showinfo("成功",
                                f"已导出 {len(self.cycle_history)} 条训练数据:\n{file_path}")
            print(f"训练数据已导出: {file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败: {e}")

    def import_training_data(self):
        path = filedialog.askopenfilename(
            title="选择训练数据CSV",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )
        if not path:
            return None, None

        expected_ch = self.num_rows * self.num_cols
        try:
            try:
                df = pd.read_csv(path, encoding='utf-8-sig')
            except UnicodeDecodeError:
                df = pd.read_csv(path, encoding='gbk')
        except Exception as e:
            messagebox.showerror("错误", f"读取CSV失败: {e}")
            return None, None

        df.columns = [str(c).strip() for c in df.columns]

        if df.shape[1] < expected_ch + 1:
            messagebox.showerror(
                "错误",
                f"CSV列数不足: 需要 {expected_ch + 1} 列 "
                f"(1列压力机力值 + {expected_ch}列ADC), 实际 {df.shape[1]} 列"
            )
            return None, None

        try:
            y = df.iloc[:, 0].astype(float).values.astype(np.float32)
            X = df.iloc[:, 1:1 + expected_ch].astype(float).values.astype(np.float32)
        except Exception as e:
            messagebox.showerror("错误", f"数据解析失败: {e}")
            return None, None

        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X, y = X[mask], y[mask]

        if len(y) < 10:
            messagebox.showwarning("警告", f"有效样本只有 {len(y)} 条, 至少需要10条")
            return None, None

        print(f"已导入训练数据: X={X.shape}, y={y.shape}  (来源: {os.path.basename(path)})")
        return X, y

    def append_training_data_from_csv(self):
        X, y = self.import_training_data()
        if X is None:
            return

        added = 0
        base_cycle_num = self.total_cycles
        for i in range(len(y)):
            adc_values = {}
            for r in range(self.num_rows):
                for c in range(self.num_cols):
                    idx = r * self.num_cols + c
                    adc_values[(r, c)] = float(X[i, idx])

            rec = {
                'cycle_number': base_cycle_num + i + 1,
                'duration': 0.0,
                'points': self.num_rows * self.num_cols,
                'data': {},
                'timestamp': 0.0,
                'cycle_timestamp': 0.0,
                'adc_values': adc_values,
                'force_values': {},
                'gauge_force': float(y[i]),
                'source': 'csv'
            }
            self.cycle_history.append(rec)
            added += 1

        self.total_cycles += added
        self.total_cycles_var.set(str(self.total_cycles))

        messagebox.showinfo("成功",
                            f"已追加 {added} 条CSV样本到当前数据集\n"
                            f"当前 cycle_history 共 {len(self.cycle_history)} 条")
        print(f"已追加 {added} 条CSV样本, 现有 {len(self.cycle_history)} 条")
        self.check_connection_status()

    # ---------------- 优化 ----------------
    def start_optimization(self):
        if not TORCH_AVAILABLE:
            messagebox.showerror("错误", "未安装PyTorch，请先安装: pip install torch")
            return

        if not self.calibration.loaded:
            messagebox.showwarning("警告", "请先加载校准文件")
            return

        if len(self.cycle_history) < 10:
            messagebox.showwarning("警告", f"数据不足，当前只有{len(self.cycle_history)}个循环，至少需要10个")
            return

        X_list = []
        y_list = []

        for cycle in self.cycle_history:
            adc_values = []
            for row in range(self.num_rows):
                for col in range(self.num_cols):
                    adc_val = cycle['adc_values'].get((row, col), 0)
                    adc_values.append(adc_val)

            X_list.append(adc_values)
            y_list.append(cycle['gauge_force'])

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        self._launch_optimization(X, y, tag="实时采集")

    def start_optimization_from_csv(self):
        if not TORCH_AVAILABLE:
            messagebox.showerror("错误", "未安装PyTorch，请先安装: pip install torch")
            return

        if not self.calibration.loaded:
            messagebox.showwarning("警告", "请先加载校准文件 (作为优化初始值)")
            return

        X, y = self.import_training_data()
        if X is None:
            return

        self._launch_optimization(X, y, tag="CSV导入")

    def _launch_optimization(self, X, y, tag=""):
        try:
            epochs = int(self.epochs_var.get())
            lr = float(self.lr_var.get())
            reg = float(self.reg_var.get())
            if epochs <= 0 or lr <= 0 or reg < 0:
                raise ValueError
        except:
            messagebox.showerror("错误", "参数无效")
            return

        self.clear_tare()

        self.optimize_btn.config(state=tk.DISABLED)
        self.optimize_csv_btn.config(state=tk.DISABLED)
        self.opt_progress['value'] = 0
        self.is_optimizing = True

        n_starts = 5 if len(y) >= 50 else 3
        print(f"[{tag}] 样本数={len(y)}, 采用 {n_starts} 个起点 (b≡0)")

        self.opt_worker = OptimWorker(
            X, y, self.calibration.params.copy(),
            epochs=epochs, lr=lr, reg=reg,
            callback=self.on_optimization_callback,
            n_starts=n_starts,
        )
        self.opt_worker.start()

        print(f"[{tag}] 开始优化: {epochs}轮, 学习率: {lr}, 正则: {reg}, 样本数: {len(y)}")

    def on_optimization_callback(self, status, *args):
        if status == 'progress':
            start_idx, overall, loss, total_epochs = args
            self.root.after(0, self.update_optimization_progress,
                            overall, start_idx, loss, total_epochs)
        elif status == 'finished':
            params, loss, evaluation = args
            self.root.after(0, self.on_optimization_finished, params, loss, evaluation)
        elif status == 'error':
            error_msg = args[0]
            self.root.after(0, self.on_optimization_error, error_msg)

    def update_optimization_progress(self, overall, start_idx, loss, total_epochs):
        self.opt_progress['value'] = overall
        print(f"[起点 {start_idx + 1}] 总进度 {overall}% | Loss: {loss:.10f}")

    def on_optimization_finished(self, params, loss, evaluation):
        self.is_optimizing = False
        self.opt_progress['value'] = 100

        params = np.asarray(params, dtype=float)
        if params.ndim == 1:
            params = params.reshape(1, -1)

        # ★ b 恒为 0
        params[:, 0] = 0.0
        for i in range(1, 5):
            params[:, i] = np.maximum(params[:, i], 0.0)
        for i in range(5, 8):
            params[:, i] = np.clip(params[:, i], 0.0, ADC_MAX_VALUE)

        # ---- 诊断 ----
        k = params[:, 5:8]
        gaps = np.diff(k, axis=1)
        min_gap = gaps.min() if gaps.size else 0.0
        s = params[:, 1:5]
        print(f"[诊断] k 最小间隔={min_gap:.2f} (应 >= 25)")
        print(f"[诊断] 斜率 s1~s4 范围: min={s.min():.6f}, max={s.max():.6f}")
        print(f"[诊断] 验证集 R²={evaluation['R2']:.6f}, "
              f"RMSE={evaluation['RMSE']:.4f}N, MaxErr={evaluation['MaxError']:.4f}N")

        self.calibration.params = params
        self.calibration.loaded = True

        self.optimize_btn.config(state=tk.NORMAL)
        self.optimize_csv_btn.config(state=tk.NORMAL)
        self.save_cal_btn.config(state=tk.NORMAL)

        result_msg = (f"优化完成! (b≡0)\n\n"
                      f"最终损失(验证集): {loss:.10f}\n"
                      f"k 最小间隔: {min_gap:.2f}\n\n"
                      f"模型性能:\n"
                      f"  R²: {evaluation['R2']:.6f}\n"
                      f"  MAE: {evaluation['MAE']:.4f} N\n"
                      f"  RMSE: {evaluation['RMSE']:.4f} N\n"
                      f"  MAPE: {evaluation['MAPE']:.4f}%\n"
                      f"  最大误差: {evaluation['MaxError']:.4f} N\n"
                      f"  逐通道最小力值: {evaluation.get('min_channel_force', 0.0):.6f} N")

        messagebox.showinfo("优化完成", result_msg)

        if messagebox.askyesno("保存参数", "是否保存优化后的校准参数?"):
            self.save_calibration()

        print(f"优化完成! ValLoss: {loss:.10f}, R²: {evaluation['R2']:.6f}, "
              f"逐通道最小力值: {evaluation.get('min_channel_force', 0.0):.6f}")

    def on_optimization_error(self, error_msg):
        self.is_optimizing = False
        self.opt_progress['value'] = 0
        self.optimize_btn.config(state=tk.NORMAL)
        self.optimize_csv_btn.config(state=tk.NORMAL)
        messagebox.showerror("优化错误", error_msg)
        print(f"优化错误: {error_msg}")

    # ============================================================
    # ★★★ UI 主循环：从队列读取 Modbus 结果 ★★★
    # ============================================================
    def update_ui(self):
        try:
            while True:
                msg_type, msg = self.rx_queue.get_nowait()

                if msg_type == "modbus":
                    results = msg
                    if not self.monitoring:
                        continue

                    self.frame_count += 1
                    self.update_force_display(results)

                    current_time = (time.time() - self.monitor_start_time
                                    if self.monitor_start_time
                                    else time.time() - self.start_time)

                    sorted_segs = sorted(results, key=lambda x: (x['row'], x['col']))

                    parts = []
                    cycle_info = ""
                    for seg in sorted_segs:
                        coord = f"({seg['row']},{seg['col']})"
                        adc_val = seg['adc']
                        channel = seg['channel']

                        display = f"CH{channel} {coord} {adc_val}"

                        if self.calibration.loaded:
                            channel_index = channel - 1
                            if channel_index < self.calibration.num_channels:
                                force = self.calibration.calc(channel_index, seg['adc'])
                                display += f" F={force:.2f}N"

                        parts.append(display)

                        # ★ 只有压力机已连接时才做循环检测
                        if self.pressure_connected:
                            coord_key = f"({seg['row']}, {seg['col']})"
                            is_cycle_boundary = self.detect_cycle(
                                coord_key, seg['voltage'], seg['adc'],
                                current_time, channel
                            )
                            if is_cycle_boundary:
                                cycle_info = f"循环{self.current_cycle}"

                    parse_text = " | ".join(parts)

                    self.tree.insert("", "end", values=(
                        self.frame_count,
                        datetime.now().strftime("%H:%M:%S"),
                        "MODBUS",
                        f"regs@{self.START_REG} x{self.REG_COUNT}",
                        parse_text.strip(),
                        cycle_info
                    ))

                    self.count_var.set(str(self.frame_count))
                    self.tree.see(self.tree.get_children()[-1])

                    if len(self.tree.get_children()) > 500:
                        self.tree.delete(self.tree.get_children()[0])

                elif msg_type == "error":
                    messagebox.showerror("错误", msg)

        except queue.Empty:
            pass

        self.root.after(50, self.update_ui)

    def clear_display(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.frame_count = 0
        self.count_var.set("0")

        self.current_cycle = 0
        self.total_cycles = 0
        self.cycle_data = {}
        self.cycle_history = []
        self.cycle_var.set("0")
        self.cycle_time_var.set("0.000s")
        self.total_cycles_var.set("0")
        self.current_cycle_timestamp = None
        self.current_cycle_end_time = None
        self.current_cycle_adc_values = {}
        self.current_cycle_force_values = {}
        self.current_cycle_gauge_force = 0.0
        self.pressure_data_history = []

        self.cycle_active = False
        self.cycle_start_time = None

        self.current_adc_values.clear()
        self.current_force_values.clear()
        self.total_force_var.set("0.000000 N")
        self.gauge_force_var.set("0.000000 N" if self.pressure_connected else "未连接")
        self.current_sensor_force = 0.0
        self.current_gauge_force = 0.0

        with self.plot_lock:
            self.plot_times.clear()
            self.plot_gauge.clear()
            self.plot_sensor.clear()

        self.check_connection_status()

    def on_close(self):
        self.disconnect()
        if self.pressure_thread:
            self.pressure_thread.disconnect()
        if self.opt_worker and self.opt_worker.is_alive():
            self.opt_worker.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = TorchHandMonitor(root)
    root.mainloop()