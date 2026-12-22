import numpy as np
import torch

from ampd.evaluation.decision import point_from_output, smape_loss_matrix, smape_optimal_point


def test_loss_matrix_shape_and_diag():
    L = smape_loss_matrix(7)
    assert L.shape == (7, 7)
    assert torch.allclose(torch.diag(L), torch.zeros(7))


def test_one_hot_optimum_is_class():
    probs = torch.zeros(1, 3, 7)
    probs[0, :, 4] = 1.0
    out = smape_optimal_point(probs)
    assert torch.equal(out, torch.full((1, 3), 4.0))


def test_bruteforce():
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(4, 2, 9), dim=-1)
    got = smape_optimal_point(probs)
    L = smape_loss_matrix(9)
    expected = torch.matmul(probs, L).argmin(dim=-1)
    assert torch.equal(got.long(), expected)


def test_point_from_output():
    reg = torch.tensor([[1.0, 2.0]])
    assert torch.equal(point_from_output(reg, "regression"), reg)
    logits = torch.zeros(1, 2, 5)
    logits[..., 2] = 10.0
    assert torch.equal(point_from_output(logits, "distribution", 5), torch.full((1, 2), 2.0))
