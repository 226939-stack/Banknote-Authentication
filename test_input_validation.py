import pytest
import numpy as np
from input_validation import validate_input

# 测试 1：正常且合法的输入
def test_valid_input():
    values = [3.6216, 8.6661, -2.8073, -0.44699]
    result = validate_input(values)
    assert result.shape == (1, 4)
    assert result.dtype == float

# 测试 2：空输入 (None)
def test_empty_input():
    with pytest.raises(ValueError):
        validate_input(None)

# 测试 3：参数数量不对 (比如只有3个)
def test_incorrect_number_of_inputs():
    with pytest.raises(ValueError):
        validate_input([1.0, 2.0, 3.0])

# 测试 4：输入了文本（非数字）
def test_non_numeric_input():
    with pytest.raises(ValueError):
        validate_input([1.0, 2.0, "abc", 4.0])

# 测试 5：输入了 NaN (缺失值)
def test_nan_input():
    with pytest.raises(ValueError):
        validate_input([1.0, 2.0, np.nan, 4.0])

# 测试 6：输入了布尔值 (True 被误当成 1)
def test_boolean_input():
    with pytest.raises(ValueError):
        validate_input([1.0, 2.0, True, 4.0])

# 测试 7：输入了合法的负数（应该通过）
def test_negative_values():
    values = [-1.0, -2.0, -3.0, -4.0]
    result = validate_input(values)
    assert result.shape == (1, 4)