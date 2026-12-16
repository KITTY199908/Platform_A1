"""D阶段：在 C 阶段基础上加入空间监督与末段约束。

核心仍是 ``hinge_optimizer_core.run_optimizer``，只是打开默认关闭的 D 开关：
  * 参数空间平滑：相邻通道（16×12 四邻域）的斜率/拐点改动量尽量一致；
  * 力场空间平滑：每样本归一化通道力图在四邻域上尽量平滑；
  * 凹性惩罚：相邻段斜率不应明显增大，避免最后一段越压越陡；
  * 有界斜率：每段斜率 s_i ≤ slope_cap_factor × y_max / 4095；
  * 末拐点数据支撑：最后拐点尽量不超过该通道训练数据最大 ADC；
  * 全 4095 虚拟输入兜底：可选（默认关闭），限制极端外推总力。
所有新增项在 epoch 30%~50% 线性 ramp，前 30% 仍是原来的 MSE + 拐点/正则，
因此 A/B/C 不传这些参数时的行为与原来完全一致。

说明：
  * 默认输出目录 D_model_debug；界面里也能直接选到本入口。
  * 想调空间强度只改下面几个常量即可；命令行还可临时覆盖
    --spatial-param-weight / --spatial-force-weight / --concavity-weight /
    --last-knot-weight / --full-scale-weight / --slope-cap-factor。
"""

from hinge_optimizer_core import run_optimizer


DEFAULT_OUTPUT_DIR = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\D_model_debug"
)

# ---- 可调权重（空间监督默认值，后续可按数据效果微调） ----
SPATIAL_PARAM_WEIGHT = 0.01      # 参数改动空间平滑
SPATIAL_FORCE_WEIGHT = 0.01      # 归一化通道力图空间平滑（内部乘192通道）
CONCAVITY_WEIGHT = 0.01          # 相邻段斜率增加惩罚（替代 B/C 的 slope_order；小权重已足够）
LAST_KNOT_WEIGHT = 0.05          # 最后拐点超出通道数据最大 ADC 的惩罚
FULL_SCALE_WEIGHT = 0.0          # 全 4095 虚拟输入兜底（默认关闭，可试 1e-4）
FULL_SCALE_RATIO = 2.0           # 全 4095 总力上限 = ratio × y_max
SLOPE_CAP_FACTOR = 1.0           # 有界斜率 cap = factor × y_max / 4095；0=关闭


if __name__ == "__main__":
    run_optimizer(
        profile_name="D_model",
        description="D阶段：空间监督 + 凹性/有界斜率 + 末段支撑约束",
        default_output=DEFAULT_OUTPUT_DIR,
        default_split_mode="group",
        mse_mode="pointwise",
        knot_order_weight=5.0,
        slope_order_weight=0.0,       # 用 concavity_weight 替代（方向相反）
        spatial_param_weight=SPATIAL_PARAM_WEIGHT,
        spatial_force_weight=SPATIAL_FORCE_WEIGHT,
        concavity_weight=CONCAVITY_WEIGHT,
        last_knot_weight=LAST_KNOT_WEIGHT,
        full_scale_weight=FULL_SCALE_WEIGHT,
        full_scale_ratio=FULL_SCALE_RATIO,
        slope_cap_factor=SLOPE_CAP_FACTOR,
    )
