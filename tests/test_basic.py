import matplotlib

matplotlib.use("Agg")  # headless for tests
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

import matplotlib_torch


@pytest.fixture(autouse=True)
def _activate():
    matplotlib_torch.activate()
    yield
    matplotlib_torch.deactivate()


def test_is_active_toggle():
    assert matplotlib_torch.is_active()
    matplotlib_torch.deactivate()
    assert not matplotlib_torch.is_active()
    matplotlib_torch.activate()
    assert matplotlib_torch.is_active()


def test_cpu_tensor():
    x = torch.arange(5, dtype=torch.float32)
    (line,) = plt.plot(x)
    np.testing.assert_array_equal(line.get_xdata(), np.arange(5))
    np.testing.assert_array_equal(line.get_ydata(), np.arange(5))


def test_cuda_tensor():
    if not torch.cuda.is_available():
        pytest.skip("no cuda")
    x = torch.arange(5, dtype=torch.float32, device="cuda")
    (line,) = plt.plot(x)
    assert isinstance(line.get_ydata(), np.ndarray)
    np.testing.assert_array_equal(line.get_ydata(), np.arange(5))


def test_grad_tensor():
    x = torch.arange(5, dtype=torch.float32, requires_grad=True)
    y = x * 2
    (line,) = plt.plot(x, y)
    np.testing.assert_array_equal(line.get_ydata(), np.arange(5) * 2)


def test_xy_both_tensors():
    x = torch.linspace(0, 1, 10)
    y = torch.linspace(1, 2, 10)
    (line,) = plt.plot(x, y)
    np.testing.assert_allclose(line.get_xdata(), np.linspace(0, 1, 10))
    np.testing.assert_allclose(line.get_ydata(), np.linspace(1, 2, 10))


def test_scatter():
    x = torch.randn(20)
    y = torch.randn(20)
    c = torch.rand(20)
    sc = plt.scatter(x, y, c=c)
    assert sc.get_offsets().shape == (20, 2)


def test_scatter_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no cuda")
    x = torch.randn(20, device="cuda")
    y = torch.randn(20, device="cuda")
    sc = plt.scatter(x, y)
    assert sc.get_offsets().shape == (20, 2)


def test_imshow():
    img = torch.rand(8, 8, 3)
    im = plt.imshow(img)
    arr = im.get_array()
    assert arr.shape == (8, 8, 3)


def test_imshow_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no cuda")
    img = torch.rand(8, 8, 3, device="cuda")
    im = plt.imshow(img)
    assert im.get_array().shape == (8, 8, 3)


def test_non_tensor_passes_through():
    # plain numpy / lists should still work alongside tensors.
    (line,) = plt.plot([1, 2, 3], np.array([4, 5, 6]))
    np.testing.assert_array_equal(line.get_ydata(), [4, 5, 6])


def test_scalar_tensor():
    # A 0-d tensor as a y value should not crash the converter.
    (line,) = plt.plot([0], torch.tensor(2.0))
    assert line.get_ydata()[0] == 2.0
