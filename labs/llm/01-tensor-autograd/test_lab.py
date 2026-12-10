import torch
from torch.nn import functional as F

from starter import MLP, cross_entropy, linear, sgd_step, softmax, train_xor


def test_linear_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(4, 3)
    w = torch.randn(2, 3)
    b = torch.randn(2)
    out = linear(x, w, b)
    assert out.shape == (4, 2)
    torch.testing.assert_close(out, x @ w.T + b)


def test_softmax_stable():
    logits = torch.tensor([[1000.0, -1000.0, 0.0]])
    out = softmax(logits)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, F.softmax(logits, dim=-1))

    torch.manual_seed(0)
    logits = torch.randn(4, 5)
    torch.testing.assert_close(softmax(logits), F.softmax(logits, dim=-1))


def test_cross_entropy_matches_torch():
    torch.manual_seed(0)
    logits = torch.randn(4, 3)
    targets = torch.tensor([0, 2, 1, 0])
    out = cross_entropy(logits, targets)
    assert out.ndim == 0
    torch.testing.assert_close(out, F.cross_entropy(logits, targets))


def test_sgd_step():
    p = torch.tensor([1.0, -2.0])
    g = torch.tensor([0.5, -0.5])
    out = sgd_step(p, g, 0.1)
    torch.testing.assert_close(out, torch.tensor([0.95, -1.95]))


def test_mlp_shape():
    torch.manual_seed(0)
    model = MLP(2, 8, 2)
    out = model(torch.randn(4, 2))
    assert out.shape == (4, 2)


def test_xor_overfits():
    model, losses = train_xor(steps=5000, lr=0.1, seed=0)
    assert len(losses) >= 5000
    assert losses[-1] < 0.05, (
        f"XOR 没收敛，最后 loss={losses[-1]:.4f}。"
        "检查 zero_grad/backward/step 顺序，或把 steps 调到 5000。"
    )

    model.eval()
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    with torch.no_grad():
        pred = model(x).argmax(dim=-1)
    assert pred.tolist() == [0, 1, 1, 0]
