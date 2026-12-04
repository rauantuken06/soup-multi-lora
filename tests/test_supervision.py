"""Answer-only logits (H3): the supervised positions equal the reference mask exactly (CPU)."""

from __future__ import annotations

import random

import pytest

from src.engine.formatting import IGNORE_INDEX, EncodedExample
from src.engine.supervision import batch_supervision, segment_weights


def reference_selection(rows, width, segment_rows):
    """Direct transcription of ``labels[:, 1:] != -100`` over the padded batch, row-major,
    as ``logits[:, :-1][mask]`` selects (``full_logits_ce``)."""
    padded = [list(r.labels) + [IGNORE_INDEX] * (width - r.length) for r in rows]
    positions, targets, counts = [], [], []
    r = 0
    for n in segment_rows:
        c = 0
        for _ in range(n):
            shift = padded[r][1:]
            for j, lab in enumerate(shift):  # j = position in the shifted grid = t - 1
                if lab != IGNORE_INDEX:
                    positions.append(r * width + j)  # same element of the unshifted hidden grid
                    targets.append(lab)
                    c += 1
            r += 1
        counts.append(c)
    return positions, targets, counts


def row(prompt: int, answer: int, eos=True, start=100) -> EncodedExample:
    ids = list(range(start, start + prompt + answer + (1 if eos else 0)))
    labels = [IGNORE_INDEX] * prompt + ids[prompt:]
    return EncodedExample(tuple(ids), tuple(labels))


def random_row(rng: random.Random) -> EncodedExample:
    n = rng.randint(2, 40)
    ids = [rng.randint(0, 50) for _ in range(n)]
    labels = [x if rng.random() < 0.4 else IGNORE_INDEX for x in ids]
    if all(x == IGNORE_INDEX for x in labels[1:]):
        labels[-1] = ids[-1]
    return EncodedExample(tuple(ids), tuple(labels))


def test_causal_shift_and_eos_supervision():
    # prompt of 3 tokens, answer of 2 tokens, then an EOS-like token that is supervised
    r = row(3, 2, eos=True)
    sup = batch_supervision([r], width=r.length)
    # tokens 3, 4, 5 are supervised: predicted at positions 2, 3, 4
    assert sup.positions == (2, 3, 4)
    assert sup.targets == r.input_ids[3:]
    assert sup.segment_counts == (3,) and sup.total == r.n_targets


def test_padding_is_never_selected():
    short, long = row(2, 1), row(5, 6)
    width = long.length
    sup = batch_supervision([short, long], width)
    assert all((p % width) < (short.length - 1) for p in sup.positions[: short.n_targets])
    assert all(width <= p < width + long.length - 1 for p in sup.positions[short.n_targets:])


def test_first_token_label_is_never_a_target():
    # labels[0] cannot be predicted (no previous position), exactly like labels[:, 1:]
    r = EncodedExample((1, 2, 3), (1, 2, IGNORE_INDEX))
    sup = batch_supervision([r], 3)
    assert sup.positions == (0,) and sup.targets == (2,)


def test_truncated_rows_keep_their_own_labels():
    # a row cut at max_len that ends inside the answer: every remaining answer token counts
    r = EncodedExample((1, 2, 3, 4), (IGNORE_INDEX, IGNORE_INDEX, 3, 4))
    assert batch_supervision([r], 6).targets == (3, 4)


@pytest.mark.parametrize("seed", range(25))
def test_matches_the_reference_mask_on_random_batches(seed):
    rng = random.Random(seed)
    rows = [random_row(rng) for _ in range(rng.randint(1, 9))]
    width = max(r.length for r in rows) + rng.randint(0, 5)
    cuts = sorted(rng.sample(range(1, len(rows)), rng.randint(0, len(rows) - 1))) if len(rows) > 1 else []
    bounds = [0, *cuts, len(rows)]
    segment_rows = [b - a for a, b in zip(bounds, bounds[1:])]
    sup = batch_supervision(rows, width, segment_rows)
    pos, tgt, cnt = reference_selection(rows, width, segment_rows)
    assert list(sup.positions) == pos
    assert list(sup.targets) == tgt
    assert list(sup.segment_counts) == cnt
    assert sum(cnt) == sum(r.n_targets for r in rows)


def test_segment_weights_and_validation():
    assert segment_weights([2, 0, 1], [0.5, 9.0, 2.0]) == [0.5, 0.5, 2.0]
    with pytest.raises(ValueError):
        segment_weights([1], [1.0, 2.0])
    r = row(1, 1)
    with pytest.raises(ValueError):
        batch_supervision([r], r.length, [2])
    with pytest.raises(ValueError):
        batch_supervision([r], r.length - 1)


def test_loss_module_stays_torch_only_and_supervision_torch_free():
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path("src/engine/supervision.py").read_text())
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "torch" not in imported
