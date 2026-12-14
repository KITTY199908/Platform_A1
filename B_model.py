"""B阶段：原始优化策略 + 统一参数矩阵输入输出。"""

from hinge_optimizer_core import run_optimizer


DEFAULT_OUTPUT_DIR = (
    r"C:\Users\MSI-1\Desktop\Tac_calib_V1\step_1\B_model_debug_261214_7"
)


if __name__ == "__main__":
    run_optimizer(
        profile_name="B_model",
        description="B阶段分段hinge参数优化",
        default_output=DEFAULT_OUTPUT_DIR,
        default_split_mode="random",
        mse_mode="legacy",                    # 使用旧版MSE计算损失
        knot_order_weight=5.0,                # 拐点顺序惩罚权重
        slope_order_weight=0.0,
    )
