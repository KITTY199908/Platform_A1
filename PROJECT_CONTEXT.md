# 触觉传感器分段 hinge 标定项目上下文

更新日期：2026-12-10  
项目目录：`C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1`

本文档用于记录项目完整演进、当前代码职责、输入输出格式、运行方法、已知问题和后续任务。新对话应先阅读本文件，再读取对应代码；不要假设新对话自动继承历史聊天记录。

---

## 1. 项目目标

本项目针对 192 通道柔性压阻触觉传感器进行总力标定。

基本目标：

1. 读取初始参数模型 `Q7.csv`。
2. 将 4 段初始模型无损扩展到指定分段数。
3. 使用 `training_data.csv` 的总力标签优化每个电极的参数。
4. 输出可继续作为下一轮初值的参数矩阵。
5. 在终端打印整体、训练集和验证集的预测误差。
6. 打印最大 10 个预测误差及对应原始 CSV 行号。

当前主目标已经从“单次优化”发展为“同一个参数矩阵在 B/C/D 之间循环优化”。

---

## 2. 数据格式

### 2.1 training_data.csv

当前文件包含：

- 第 1 列：压力机总力标签，单位为 N。
- 后续 192 列：`16×12` 触觉阵列 ADC。
- 每一行是一帧数据。
- 第一行是表头。

当前数据概况：

| 项目 | 数值 |
|---|---:|
| 有效样本 | 2074 |
| 力值范围 | -0.14 到 26.66 N |
| 力值中位数 | 约 1.49 N |
| 全零 ADC 样本 | 798 |
| 真实零力样本 | 358 |
| ADC 最大值 | 2753 |

代码保留原始 CSV 行号：

- 表头算第 1 行。
- 第一条数据算第 2 行。
- 被剔除的无效样本不会导致后续行号重新编号。

### 2.2 参数矩阵

统一参数格式：

```text
[b, s1...sS, k1...k(S-1)]
```

其中：

- `S` 是 hinge 分段数。
- `b` 固定为 0。
- 斜率数量等于分段数 `S`。
- 拐点数量等于 `S-1`。
- 参数矩阵列数等于 `2S`。
- 参数矩阵行数固定为 192。

示例：

| 分段数 | 参数列数 | 标准文件名 |
|---:|---:|---|
| 4 | 8 | `initial_params_192x8.csv` |
| 8 | 16 | `initial_params_192x16.csv` |
| 10 | 20 | `initial_params_192x20.csv` |

Python 会从输入矩阵列数自动推断分段数：

```text
S = 参数矩阵列数 / 2
```

因此 B/C/D 不再写死 4 段或 8 段。

---

## 3. Hinge 模型定义

单电极模型：

```text
f_j(x) = b_j
       + s1_j*x
       + (s2_j-s1_j)*ReLU(x-k1_j)
       + ...
       + (sS_j-s(S-1)_j)*ReLU(x-k(S-1)_j)
```

单通道坐标：

- 横坐标：该电极的 ADC 值。
- 纵坐标：该电极的预测力贡献，单位为 N。

总力预测：

```text
force_total = sum_j f_j(ADC_j)
```

训练时，`force_total` 与 `training_data.csv` 第 1 列总力标签计算损失。

参数约束：

- `b=0`。
- 斜率通过 Softplus 保证大于 0。
- 拐点通过 Sigmoid 限制在 `[0, 4095]`。
- 单通道输出通过 clamp 限制为非负。
- 拐点通过软惩罚保持递增和最小间隔。

物理方向说明：

- 当前项目把“ADC 饱和”解释为 `ADC(F)` 随力增加先快后缓。
- 因为模型学习反函数 `F(ADC)`，所以代码中的斜率软约束方向是：

```text
s1 <= s2 <= ... <= sS
```

- 在 `ADC` 横轴、`F` 纵轴图中，高 ADC 段可能显得更陡，这是反函数方向造成的。

---

## 4. 代码演进链

### 4.1 A：最原始程序

文件：

```text
A_Luzeren.py
```

职责：

- 原始数据采集和 GUI。
- 包含原始 hinge 训练逻辑。
- 包含串口、Modbus、训练数据导入导出和可视化等完整流程。

该文件是项目起点，不应作为当前优化主线直接修改。

### 4.2 B：抽取原始训练段

历史文件：

```text
B_model.py
B_model.m
```

思路：

- 从 A 中抽取模型训练部分。
- 输入 Q7 初始参数和训练数据。
- 输出优化参数。
- MATLAB 版本主要用于梳理 Python 逻辑和改善过程可视化。

当前 `B_model.py` 已重构为统一接口包装器。

当前 B 策略：

- 随机逐样本训练/验证划分。
- 保留原始 B 的广播 MSE 计算方式。
- 拐点顺序软约束权重为 5。
- 斜率顺序软约束权重为 0。

B 的广播 MSE 属于历史行为，仅用于复现实验。C/D 使用逐样本点对点 MSE。

### 4.3 C：数据划分和损失修正

文件：

```text
C_model.py
C_model.m
C_model_cnn.py
```

核心改进：

- 数据划分从随机逐样本划分改为连续加载片段分组划分。
- 修正 MSE 的广播问题，改为逐样本点对点加权 MSE。
- 增加拐点顺序约束。
- 增加 ADC 饱和斜率顺序软约束。

分组划分逻辑：

1. 连续至少 3 个 `force <= 0.15 N` 的点视为加载间隔。
2. 每个连续加载片段作为完整组。
3. 验证集按力值区间分层选择。
4. 同一完整加载片段不会同时进入训练集和验证集。

当前 C 策略：

- `split_mode=group`
- `mse_mode=pointwise`
- `knot_order_weight=5`
- `slope_order_weight=2`

### 4.4 C_model_cnn：空间残差尝试

目的：

- 在参数 hinge 模型上增加 CNN 残差补偿。
- 尝试从 `16×12` ADC 中提取总力无法解释的空间误差。

两种模式：

- `residual`：输出一个总力残差。
- `spatial`：输出 `16×12` 空间残差图，其和为总力残差。

实际结果不理想：

- 大多数真实 0 N 被预测为约 0.15 N。
- 主要原因不是随机漂移，而是数据中 192 路 ADC 全零时标签不唯一。
- 全零 ADC 共 798 条。
- 其中 339 条真实力为 0。
- 459 条真实力大于 0，最大约 1.34 N。
- 全零 ADC 对应的力值均值为 0.1455 N。
- CNN 对所有全零 ADC 帧输出约 0.1512 N 的相同残差。

结论：

- 同一静态输入对应多个不同标签时，MSE 最优解是条件均值。
- 当前逐帧静态模型无法区分全零 ADC 下的真实零力、ADC 死区、采样不同步和低力无响应。

当前 `C_model_cnn.py` 属于旧分支：

- 仍从 `B_model` 导入。
- `B_model.py` 已重构，不再提供其所需旧常量。
- 当前不能直接运行。
- 暂不纳入 B/C/D 主线。

### 4.5 D：分段细化和指标输出

文件：

```text
D_model.py
```

核心目的：

- 从 4 段细化到 8 段或更多段。
- 保留可继续优化的参数矩阵。
- 输出 R2、MAE、RMSE、最大预测误差。
- 输出最大 10 个预测误差及原始 CSV 行号。

当前 D 策略：

- `split_mode=group`
- `mse_mode=pointwise`
- `knot_order_weight=5`
- `slope_order_weight=2`

当前 C 和 D 的优化配置基本相同，差异主要体现在默认输出目录和阶段命名。后续需要决定 D 是否应保留独立策略，还是作为 C 的别名执行器。

---

## 5. 当前主文件职责

| 文件 | 当前职责 |
|---|---|
| `Q7_to_initial_params_192.m` | 将 Q7.csv 的 4 段模型无损展开为任意 `S` 段初始矩阵 |
| `initial_params_192x20.csv` | 当前 10 段初始参数矩阵 |
| `hinge_optimizer_core.py` | 统一模型、数据读取、划分、训练、指标和输出 |
| `B_model.py` | B 配置包装器：随机划分、旧版 MSE |
| `C_model.py` | C 配置包装器：分组划分、点对点 MSE、饱和约束 |
| `D_model.py` | D 配置包装器：统一接口和终端误差汇总 |
| `C_model_cnn.py` | 旧 CNN 残差实验，当前不在主线且需修复 |
| `B_model.m` | 旧 MATLAB B 实现 |
| `C_model.m` | 旧 MATLAB C 实现 |
| `A_Luzeren.py` | 原始 GUI 和原始训练逻辑 |

B/C/D 不再互相导入，只共同依赖 `hinge_optimizer_core.py`。

---

## 6. Q7 到初始参数矩阵

文件：

```text
Q7_to_initial_params_192.m
```

分段数由全局变量控制：

```matlab
global HINGE_NUM_SEGMENTS
HINGE_NUM_SEGMENTS = 10;
```

当前配置为 10 段，因此输出：

```text
initial_params_192x20.csv
```

要求：

- `HINGE_NUM_SEGMENTS >= 4`。
- Q7 原始模型固定为 4 段。
- 新模型必须能精确复现 Q7 的 4 段函数。

扩展方法：

1. 保留原 `k1/k2/k3`。
2. 将新增拐点优先放入当前最长的原分段。
3. 同一条原分段拆分后使用相同斜率。
4. 展开前后在 ADC 全范围内函数值不变。

脚本会验证：

- 参数无 NaN/Inf。
- 拐点严格递增。
- 展开前后最大函数误差。
- 输出矩阵形状。

MATLAB 调用：

```matlab
result = Q7_to_initial_params_192;
```

注意：

- 当前环境通过 `matlab -batch` 启动 MATLAB 会返回系统级 `Exit Status 1`。
- 这不代表脚本逻辑错误，但终端自动化验证无法执行。
- MATLAB 算法已用等价的 Python 镜像与现有初始矩阵核对，误差约为 `5e-12 N`。

---

## 7. 统一 Python 优化入口

公共文件：

```text
hinge_optimizer_core.py
```

顶部手动配置：

```python
DEFAULT_INITIAL_PARAMS_CSV = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\initial_params_192x20.csv"
)

DEFAULT_TRAINING_DATA_CSV = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\training_data.csv"
)
```

修改分段数后：

1. 修改 MATLAB 中的 `HINGE_NUM_SEGMENTS`。
2. 重新运行 MATLAB 生成新的 `initial_params_192x{2S}.csv`。
3. 修改 Python 中的 `DEFAULT_INITIAL_PARAMS_CSV`。
4. B/C/D 的默认输入会自动使用新文件。

也可以不改默认值，用命令行覆盖：

```powershell
python C_model.py --init-params path\to\initial_params_192x20.csv
```

---

## 8. 训练流程

统一训练流程：

1. 读取参数矩阵并推断分段数。
2. 读取 training_data.csv。
3. 校验数据通道数与参数行数。
4. 按 B/C 配置划分训练集和验证集。
5. 构建 50-bin 逆频率样本权重。
6. 多起点初始化。
7. 前 10% 进行学习率 warmup。
8. 前 30% 冻结拐点，只更新斜率。
9. 解冻拐点后学习率降为基准学习率的 0.3。
10. 使用 AdamW 优化。
11. 使用 ReduceLROnPlateau 调整学习率。
12. 每 100 轮评估验证集。
13. 验证集连续 10 次无改善则早停。
14. 恢复验证集最优参数。
15. 使用 L-BFGS 精调。
16. 计算总体、训练集和验证集指标。
17. 输出优化参数和预测结果。

主要超参数：

| 参数 | 默认值 |
|---|---:|
| epochs | 5000 |
| learning rate | 0.03 |
| starts | 10 |
| regularization | 1e-6 |
| warmup ratio | 0.10 |
| freeze knot ratio | 0.30 |
| eval every | 100 |
| patience | 10 |
| L-BFGS max iter | 60 |
| validation ratio | 0.20 |
| random seed | 42 |
| min knot gap | 25 ADC |

---

## 9. 损失函数

### 9.1 B legacy MSE

B 保留原始代码的广播形式：

```python
pred = channel_output.sum(dim=1, keepdim=True)
force_weight = 1.0 / (target + 1.0)
mse = mean((pred - target) ** 2 * force_weight * sample_weight)
```

这里 `pred-target` 会产生 `B×B` 广播，不是通常意义的逐样本点对点 MSE。

### 9.2 C/D pointwise MSE

C/D 使用：

```python
pred = channel_output.sum(dim=1)
force_weight = 1.0 / (target + 1.0)
mse = mean(
    (pred - target) ** 2
    * force_weight
    * sample_weight
)
```

这是当前推荐的损失形式。

### 9.3 样本权重

使用 50-bin 逆频率权重：

```text
weight = 1 / (bin_count + 1)
```

随后归一化到平均值为 1。

该权重会降低常见力值区间的单样本权重，提高稀有区间权重。

### 9.4 拐点顺序软约束

```text
sum(ReLU(min_gap - (k(i+1)-ki)))
```

### 9.5 斜率饱和软约束

C/D 使用：

```text
sum(ReLU((si-s(i+1))/(si+s(i+1)+eps)))
```

目标方向：

```text
s1 <= s2 <= ... <= sS
```

---

## 10. 数据划分

### 10.1 B：random

- 随机打乱所有样本。
- 前 20% 作为验证集。
- 保留原始 B 实验行为。

### 10.2 C/D：group

- 连续至少 3 个低力点作为加载边界。
- 完整连续加载片段进入同一侧。
- 在候选完整片段组合中搜索验证集。
- 同时匹配训练/验证样本比例和四个力值区间分布。

该方法用于减少相邻帧泄漏。

仍然存在的风险：

- 如果数据本身没有明显的低力重置点，分组可能不准确。
- 当前仍只有一个验证划分，不是完整 Group K-Fold。

---

## 11. 终端指标

每次运行会打印：

```text
总体: R2, MAE, RMSE, MaxError
训练集: R2, MAE, RMSE, MaxError
验证集: R2, MAE, RMSE, MaxError
```

误差定义：

```text
error = pred - true
abs_error = abs(error)
```

最大 10 个误差按 `abs_error` 从大到小排序，打印：

- 排名
- 原始 CSV 行号
- train/validation
- 真实力值
- 预测力值
- 带符号误差
- 绝对误差

这些误差汇总不单独保存文件。

---

## 12. 输出文件

每个 B/C/D 输出目录包含：

### optimized_params_192x{2S}.csv

最重要的文件。

用途：

- 作为下一阶段 `--init-params` 输入。
- 包含可解释的物理参数。
- 支持 B -> C -> D -> B 循环优化。

### training_predictions.csv

包含：

- `split`
- `source_row`
- `true_force_N`
- `pred_force_N`
- `error_N`
- `abs_error_N`

### model_checkpoint.pt

PyTorch 检查点，包含：

- 当前 profile
- 分段数
- 输入参数矩阵
- 优化后参数矩阵
- 模型 `state_dict`

用途：

- 完整备份。
- 后续增加断点续训。
- PyTorch 内部恢复。

当前 B/C/D 还没有实现 `--resume-checkpoint`，所以循环优化优先使用 CSV。

### metrics.json

仅保存运行元信息：

```json
{
  "profile": "C_model",
  "num_segments": 10,
  "best_start": 1,
  "best_validation_mse": 0.123
}
```

不保存 R2、MAE、RMSE 和 Top10。

---

## 13. 标准运行命令

先生成 10 段初始矩阵：

```matlab
result = Q7_to_initial_params_192;
```

然后：

```powershell
python B_model.py
```

使用 B 输出运行 C：

```powershell
python C_model.py --init-params B_model_debug\optimized_params_192x20.csv
```

使用 C 输出运行 D：

```powershell
python D_model.py --init-params C_model_debug\optimized_params_192x20.csv
```

继续循环：

```powershell
python B_model.py --init-params D_model_debug\optimized_params_192x20.csv
```

允许命令行覆盖训练参数：

```powershell
python C_model.py `
  --init-params C:\path\initial_params_192x20.csv `
  --epochs 1000 `
  --starts 3 `
  --split-mode group
```

---

## 14. 已知问题

### 14.1 C_model_cnn 已过时

`C_model_cnn.py` 仍导入旧 `B_model` API，当前会报：

```text
ImportError: cannot import name 'GROUP_MIN_REST_SAMPLES' from 'B_model'
```

在修复前，不应把 CNN 分支纳入 B/C/D 自动循环。

### 14.2 MATLAB B/C 与 Python 主线未完全同步

当前主线是：

```text
Q7_to_initial_params_192.m
hinge_optimizer_core.py
B_model.py
C_model.py
D_model.py
```

`B_model.m` 和 `C_model.m` 仍保留旧实现，没有完全接入可变分段数和统一输出格式。

### 14.3 C 和 D 当前策略几乎相同

二者都使用：

- group split
- pointwise MSE
- knot order 5
- slope order 2

目前区别主要是输出目录和阶段名。需要决定后续是否给 D 独立策略。

### 14.4 参数可辨识性不足

只有总力监督，192 个电极的独立参数不能唯一辨识。

可能出现：

- 某通道斜率接近 0。
- 多通道参数互相补偿。
- 总力拟合较好但空间分解不合理。

### 14.5 ADC 全零标签歧义

798 条全零 ADC 数据中，459 条力值大于 0。

静态逐帧模型无法区分：

- 真正零力。
- ADC 死区。
- 力与 ADC 采样不同步。
- 低力下 ADC 无响应。
- 加载历史导致的零点差异。

### 14.6 最终验证仍偏乐观

当前验证集来自同一批加载实验，不是独立日期、独立安装或独立传感器测试。

---

## 15. 后续任务

### 优先级 1：确认 10 段主线稳定

- 运行 B/C/D 的 10 段循环。
- 检查输出矩阵始终为 `192×20`。
- 检查每阶段是否都能继续作为下一阶段输入。
- 检查 Top10 行号是否与原始 CSV 对齐。

### 优先级 2：区分 C 和 D

建议明确：

- C 负责数据划分、损失和饱和约束。
- D 负责分段数量或特定精调策略。

避免 C/D 完全同质。

### 优先级 3：增加独立测试集

建议按以下条件留出完整测试集：

- 独立实验日期。
- 独立加载循环。
- 独立安装状态。
- 不同加载速度或接触位置。

当前全部数据联调指标不能替代独立测试。

### 优先级 4：处理全零 ADC 歧义

可选方案：

- 修复力与 ADC 时间同步。
- 设置明确的 ADC/力死区。
- 对 `ADC全零` 增加门控。
- 引入上一帧、时间、加载方向和接触状态。
- 对无效全零但非零力的数据单独清洗。

### 优先级 5：修复或归档 CNN

如果继续 CNN：

- 改为依赖 `hinge_optimizer_core.py`。
- 保持与 C/D 相同的数据划分。
- 增加零输入门控。
- 增加空间平滑和物理先验。
- 提供独立测试集评估。

如果暂不继续，应把 `C_model_cnn.py` 标记为实验归档，避免误用。

### 优先级 6：断点续训

当前已经保存 `.pt`，但还没有加载入口。

可增加：

```text
--resume-checkpoint path\to\model_checkpoint.pt
```

需要恢复：

- 参数矩阵。
- 模型状态。
- AdamW 状态。
- epoch。
- 初始正则锚点。

### 优先级 7：同步 MATLAB B/C

如果 MATLAB 也要参与循环优化，应：

- 支持可变分段数。
- 使用相同参数列格式。
- 输出相同的 `optimized_params_192x{2S}.csv`。
- 修正验证集和终端指标。

---

## 16. 当前关键配置

当前 MATLAB：

```text
HINGE_NUM_SEGMENTS = 10
```

当前初始矩阵：

```text
initial_params_192x20.csv
shape = 192×20
min_k_gap ≈ 25 ADC
```

当前 Python 默认输入：

```text
C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\initial_params_192x20.csv
```

当前默认输出目录：

```text
B_model_debug
C_model_debug
D_model_debug
```

---

## 17. 不可破坏的约束

后续修改应保持：

1. `b=0`。
2. 斜率为正。
3. 拐点严格递增。
4. 参数矩阵行数为 192。
5. 参数矩阵列数为 `2S`。
6. 输出文件名为 `optimized_params_192x{2S}.csv`。
7. B/C/D 输出可直接作为下一阶段输入。
8. 原始 CSV 行号不能被重新编号。
9. 误差定义保持 `pred-true`。
10. Top10 按绝对误差排序。

---

## 18. 新对话接手说明

新对话开始时建议先执行：

1. 阅读本文件。
2. 查看 `Get-ChildItem` 当前文件状态。
3. 阅读 `hinge_optimizer_core.py` 顶部配置。
4. 阅读 `B_model.py`、`C_model.py`、`D_model.py`。
5. 阅读 `Q7_to_initial_params_192.m`。
6. 运行 `python -m py_compile`。
7. 用一份现有参数矩阵做单轮 smoke test。

不要默认：

- 新对话继承旧聊天上下文。
- `C_model_cnn.py` 仍然可运行。
- `B_model.m` / `C_model.m` 已与 Python 主线同步。
- 所有历史输出目录中的结果都来自当前代码版本。

