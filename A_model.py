"""A阶段：复原旧 optimize_calibration.py 的训练过程（4段 / 192x8 参数）。

与旧程序等价的点（全部由参数矩阵列数 + 下面的开关保证）：
  * 初始参数由 --init-params 指定（如 initial_params_192x8.csv，即旧 Q7.csv 的变换结果）；
  * 验证集：默认随机划分 20%，验证集 loss 按旧程序写法（legacy_validation=True）；
  * 早停 PATIENCE=5，每 100 epoch 评估一次；
  * 多起点默认 5 次，正则锚点为“该起点扰动后的初值”（anchor_per_start=True）；
  * 损失：加权 MSE + 拐点顺序惩罚 5.0 + 参数正则（无斜率单调惩罚）。
其余（数据去基线清洗、输出文件、日志、UI 终端）与 B/C/D 完全一致。

说明：通过界面运行 A_model 时，请把“起点数”设为 5（在模型下拉框被选中时
界面会自动把起点数切换为该入口的 default_starts=5）。命令行直接运行时
--starts 默认即 5，可用 --starts 覆盖。
"""

from hinge_optimizer_core import run_optimizer


DEFAULT_OUTPUT_DIR = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\A_model_debug_4"
)


if __name__ == "__main__":
    run_optimizer(
        profile_name="A_model",
        description="A阶段：复原 optimize_calibration.py 训练过程（4段8参数）",
        default_output=DEFAULT_OUTPUT_DIR,
        default_split_mode="random",
        mse_mode="legacy",                    # 旧版 MSE 计算损失
        knot_order_weight=5.0,                # 拐点顺序惩罚权重（旧程序固定 5.0）
        slope_order_weight=0.0,               # 旧程序无斜率单调惩罚
        default_starts=5,                     # 旧程序 N_STARTS=5
        patience=5,                           # 旧程序  PATIENCE=5
        anchor_per_start=True,                # 旧程序  正则锚定当前起点初值
        legacy_validation=True,               # 旧程序  验证集 loss 计算方式
    )
