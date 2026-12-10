"""D阶段：统一参数矩阵优化与终端误差汇总。"""

from hinge_optimizer_core import run_optimizer


DEFAULT_OUTPUT_DIR = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\D_model_debug"
)


if __name__ == "__main__":
    run_optimizer(
        profile_name="D_model",
        description="D阶段分段hinge参数优化",
        default_output=DEFAULT_OUTPUT_DIR,
        default_split_mode="group",
        mse_mode="pointwise",
        knot_order_weight=5.0,
        slope_order_weight=2.0,
    )
