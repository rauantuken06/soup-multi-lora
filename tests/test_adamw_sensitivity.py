"""Why "compare adapters after one AdamW step" cannot test microbatch equivalence.

Executable explanation of the Kaggle failure of the former GPU test
``test_microbatch_split_does_not_change_the_step`` (observed: worst diff
3.9979961e-4, max|B| 1.99999966e-4, lr 2e-4). Pure Python, using the AdamW
update rule of ``torch.optim.AdamW`` (decoupled weight decay, bias correction).
"""

from __future__ import annotations

import math

import pytest

LR, B1, B2, EPS, WD = 2e-4, 0.9, 0.999, 1e-8, 0.01


def adamw_first_step(p: float, g: float) -> float:
    m, v = (1 - B1) * g, (1 - B2) * g * g
    m_hat, v_hat = m / (1 - B1), v / (1 - B2)
    return p * (1 - LR * WD) - LR * m_hat / (math.sqrt(v_hat) + EPS)


def test_first_step_is_sign_of_gradient_times_lr():
    for g in (5.9e-2, 1e-3, 2e-5, -7e-4):
        assert abs(adamw_first_step(0.0, g)) == pytest.approx(LR, rel=1e-3)
    # Observed max|B| = 1.99999966e-4 corresponds to |g| ~ 0.059 on a B entry that started at 0.
    assert abs(adamw_first_step(0.0, 5.9e-2)) == pytest.approx(1.99999966e-4, rel=1e-6)


def test_tiny_gradient_noise_becomes_two_lr():
    """Two gradients that agree to 1e-4 relative (fp16-level noise) but differ in the
    sign of one near-zero element give a ~2*lr difference in that parameter."""
    g_big = [5.9e-2, -3.1e-2, 2.0e-5, 1.2e-2]
    g_small = [5.9e-2 * (1 + 1e-5), -3.1e-2, -2.0e-5, 1.2e-2]  # one sign flip at |g| = 2e-5
    rel = math.sqrt(sum((a - b) ** 2 for a, b in zip(g_big, g_small))) / math.sqrt(sum(a * a for a in g_big))
    assert rel < 1e-3  # gradients agree far better than any fp16 tolerance
    diffs = [abs(adamw_first_step(0.0, a) - adamw_first_step(0.0, b)) for a, b in zip(g_big, g_small)]
    worst = max(diffs)
    assert worst == pytest.approx(3.9979961e-4, rel=1e-3)  # the value observed on Kaggle
    max_b = max(abs(adamw_first_step(0.0, a)) for a in g_big)
    assert worst > 0.05 * max_b  # the old assertion fails although nothing is wrong
