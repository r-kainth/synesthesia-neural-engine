"""Smoke tests: the uv environment has a working CPU build of PyTorch."""

import torch


def test_broadcast_multiply() -> None:
    a = torch.tensor([[1, 2, 3], [7, 8, 9]])
    b = torch.tensor([4, 5, 6])

    # (2, 3) * (3,): b is broadcast across both rows, element by element.
    assert torch.equal(a * b, torch.tensor([[4, 10, 18], [28, 40, 54]]))


def test_matmul_with_vector() -> None:
    a = torch.tensor([[1, 2, 3], [7, 8, 9]])
    b = torch.tensor([4, 5, 6])

    # (2, 3) @ (3,): a 1-D right operand is treated as a column vector,
    # so each row of a is dot-producted with b, giving shape (2,).
    result = a @ b
    assert result.dtype == torch.int64
    assert torch.equal(result, torch.tensor([32, 122]))


def test_default_device_is_cpu() -> None:
    assert torch.tensor([1.0]).device.type == "cpu"
