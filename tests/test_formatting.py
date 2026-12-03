"""Encoder plumbing around soup-cli's formatting/label functions (injected fakes)."""

from __future__ import annotations

import pytest

from src.core.jobs import Example
from src.engine.formatting import (
    IGNORE_INDEX,
    EncodedExample,
    FormattingError,
    NoSupervisedTokensError,
    SoupEncoder,
    alpaca_row,
)

X = IGNORE_INDEX


class Recorder:
    """Fake soup functions that record exactly what they were called with."""

    def __init__(self, ids, labels, converted=True):
        self.ids, self.labels, self.converted = ids, labels, converted
        self.format_calls: list = []
        self.label_calls: list = []

    def format_fn(self, row, fmt):
        self.format_calls.append((row, fmt))
        if not self.converted:
            return None
        return {"messages": [{"role": "user", "content": row["instruction"]},
                             {"role": "assistant", "content": row["output"]}]}

    def label_fn(self, messages, tokenizer, max_length):
        self.label_calls.append((messages, tokenizer, max_length))
        return {"input_ids": list(self.ids[:max_length]), "labels": list(self.labels[:max_length]),
                "attention_mask": [1] * min(len(self.ids), max_length)}


TOK = object()


def encoder(rec: Recorder) -> SoupEncoder:
    return SoupEncoder(TOK, format_fn=rec.format_fn, label_fn=rec.label_fn)


def test_alpaca_row_matches_harness_record_shape():
    assert alpaca_row(Example("do", "", "ok")) == {"instruction": "do", "output": "ok"}
    assert alpaca_row(Example("do", "ctx", "ok")) == {"instruction": "do", "input": "ctx", "output": "ok"}


def test_encoder_calls_soup_like_the_harness_fitter():
    rec = Recorder(ids=[1, 2, 3, 4, 5], labels=[X, X, 3, 4, 5])
    enc = encoder(rec).encode(Example("q", "ctx", "a"), max_len=256)
    assert rec.format_calls == [({"instruction": "q", "input": "ctx", "output": "a"}, "alpaca")]
    (_msgs, tok, max_len), = rec.label_calls
    assert tok is TOK and max_len == 256
    assert enc.input_ids == (1, 2, 3, 4, 5)
    assert enc.labels == (X, X, 3, 4, 5)


def test_target_count_uses_shifted_labels():
    assert EncodedExample((1, 2, 3), (1, X, 3)).n_targets == 1  # labels[0] never counts
    assert EncodedExample((1, 2, 3), (X, 2, 3)).n_targets == 2
    assert EncodedExample((1, 2, 3), (X, X, X)).n_targets == 0


def test_truncation_that_removes_all_targets_fails_like_soup():
    rec = Recorder(ids=list(range(10)), labels=[X] * 8 + [8, 9])
    with pytest.raises(NoSupervisedTokensError):
        encoder(rec).encode(Example("q", "", "a"), max_len=8)
    # Only position 0 supervised: no shifted target either.
    rec2 = Recorder(ids=[1, 2], labels=[1, X])
    with pytest.raises(NoSupervisedTokensError):
        encoder(rec2).encode(Example("q", "", "a"), max_len=128)


def test_encode_all_reports_failing_example_index():
    good = Recorder(ids=[1, 2, 3], labels=[X, 2, 3])
    e = encoder(good)
    assert len(e.encode_all([Example("a", "", "b")] * 3, 128)) == 3
    bad = Recorder(ids=[1, 2], labels=[X, X])
    with pytest.raises(NoSupervisedTokensError, match="example 0"):
        encoder(bad).encode_all([Example("a", "", "b")], 128)


def test_malformed_outputs_rejected():
    with pytest.raises(FormattingError):
        encoder(Recorder([1], [1], converted=False)).encode(Example("a", "", "b"), 128)

    class Mismatch(Recorder):
        def label_fn(self, messages, tokenizer, max_length):
            return {"input_ids": [1, 2, 3], "labels": [X, 2]}

    with pytest.raises(FormattingError):
        encoder(Mismatch([], [])).encode(Example("a", "", "b"), 128)

    class TooLong(Recorder):
        def label_fn(self, messages, tokenizer, max_length):
            return {"input_ids": list(range(max_length + 1)), "labels": [5] * (max_length + 1)}

    with pytest.raises(FormattingError):
        encoder(TooLong([], [])).encode(Example("a", "", "b"), 128)


def test_default_encoder_requires_soup_cli():
    """Production loads soup-cli; without it the engine cannot be constructed."""
    try:
        import soup_cli  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            SoupEncoder(TOK)
    else:  # pragma: no cover - only on machines with soup-cli
        pytest.skip("soup-cli installed; covered by GPU tests")
