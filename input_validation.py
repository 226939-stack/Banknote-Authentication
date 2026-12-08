import numpy as np

FEATURE_NAMES = ["variance", "skewness", "curtosis", "entropy"]

def validate_input(values):
    """
    验证用户输入的 4 个特征值是否合法。
    如果合法，返回模型所需的二维数组格式；如果非法，抛出 ValueError。
    """
    # 1. 检查是否为空
    if values is None:
        raise ValueError("Input cannot be empty.")

    # 2. 检查输入数量是否刚好是 4 个
    if len(values) != 4:
        raise ValueError("Exactly four input values are required.")

    validated_values = []
    for name, value in zip(FEATURE_NAMES, values):
        # 3. 排除布尔值（True/False 在 Python 里会被当作 1 和 0，必须单独拦截）
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a numeric value.")

        # 4. 必须是数字（整数或浮点数）
        if not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be a numeric value.")

        # 5. 不能是 NaN（缺失值）或 无穷大 (Infinity)
        if np.isnan(value) or np.isinf(value):
            raise ValueError(f"{name} must be a finite number.")

        validated_values.append(float(value))

    # 6. 将一维列表转换为模型所需的二维数组 (1行4列)
    return np.array(validated_values).reshape(1, 4)