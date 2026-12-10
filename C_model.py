"""C阶段：分组划分、逐样本MSE与饱和软约束。"""

from hinge_optimizer_core import run_optimizer


DEFAULT_OUTPUT_DIR = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\C_model_debug"
)


if __name__ == "__main__":
    run_optimizer(
        profile_name="C_model",
        description="C阶段分段hinge参数优化",
        default_output=DEFAULT_OUTPUT_DIR,
        default_split_mode="group",
        mse_mode="pointwise",
        knot_order_weight=5.0,
        slope_order_weight=2.0,
    )
