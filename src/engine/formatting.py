"""Example formatting and assistant-only labels (reference: soup-cli==0.78.0).

Production calls soup-cli's own functions, exactly as the harness's
``soup_ref.Fitter.encode`` does:

    messages = soup_cli.data.formats.format_to_messages(row, "alpaca")
    out = soup_cli.data.loss_mask.build_assistant_only_labels(
        messages["messages"], tokenizer, max_length=max_len)

so the token ids and labels match the reference by construction instead of by
re-implementation. Verified by reading the soup-cli 0.78.0 source:

* alpaca -> user = ``f"{instruction}\\n{input}".strip()`` if input else
  ``instruction``; assistant = ``output``; a missing/empty input is ignored.
* Qwen3's chat template has no ``{% generation %}`` markers, so soup takes
  its incremental-render fallback: the labels are the token delta between
  rendering ``[user]`` and ``[user, assistant]``. That delta is the assistant
  header, the empty ``<think></think>`` block, the answer, ``<|im_end|>``
  and the trailing newline. Everything else is -100.
* Truncation keeps the first ``max_length`` tokens (ids and labels alike).
* soup rejects a row whose *shifted* labels (``labels[1:]``) have no target
  (``NoCausalLossTargetError``), and ``soup train`` then aborts the run.
  We mirror that: such a job fails with a clear error instead of training
  on a different set of examples. (The harness's generator only emits rows
  with >= 4 shifted targets, so this does not occur in scored jobs.)

The soup functions and tokenizer are injected, so this module is testable on
CPU without soup-cli, transformers or torch installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from src.core.jobs import Example

IGNORE_INDEX = -100

FormatFn = Callable[[dict, str], Optional[dict]]
LabelFn = Callable[..., dict]


class FormattingError(ValueError):
    """An example cannot be encoded the way the reference encodes it."""


class NoSupervisedTokensError(FormattingError):
    """After truncation the example has no shifted causal-LM target."""


@dataclass(frozen=True)
class EncodedExample:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.input_ids)

    @property
    def n_targets(self) -> int:
        """Tokens that contribute to the loss after the causal shift."""
        return sum(1 for x in self.labels[1:] if x != IGNORE_INDEX)


def alpaca_row(example: Example) -> dict:
    """The alpaca record exactly as the harness hands it to soup.

    ``input`` is omitted when empty (dolly rows without context have no
    ``input`` key); soup treats a missing and an empty input identically.
    """
    row = {"instruction": example.instruction, "output": example.output}
    if example.input:
        row["input"] = example.input
    return row


def _load_soup_functions() -> tuple[FormatFn, LabelFn]:
    from soup_cli.data.formats import format_to_messages
    from soup_cli.data.loss_mask import build_assistant_only_labels

    return format_to_messages, build_assistant_only_labels


class SoupEncoder:
    def __init__(
        self,
        tokenizer: Any,
        format_fn: Optional[FormatFn] = None,
        label_fn: Optional[LabelFn] = None,
    ) -> None:
        if format_fn is None or label_fn is None:
            default_format, default_label = _load_soup_functions()
            format_fn = format_fn or default_format
            label_fn = label_fn or default_label
        self._tok = tokenizer
        self._format = format_fn
        self._label = label_fn

    def encode(self, example: Example, max_len: int) -> EncodedExample:
        converted = self._format(alpaca_row(example), "alpaca")
        if not converted or "messages" not in converted:
            raise FormattingError("soup-cli rejected the alpaca record")
        out = self._label(converted["messages"], self._tok, max_length=max_len)
        ids = [int(x) for x in out["input_ids"]]
        labels = [int(x) for x in out["labels"]]
        if len(ids) != len(labels):
            raise FormattingError("input_ids and labels differ in length")
        if not ids or len(ids) > max_len:
            raise FormattingError(f"encoded length {len(ids)} outside (0, {max_len}]")
        enc = EncodedExample(tuple(ids), tuple(labels))
        if enc.n_targets == 0:
            raise NoSupervisedTokensError(
                f"no causal-loss target remains after truncation at max_len={max_len}"
            )
        return enc

    def encode_all(self, examples: Sequence[Example], max_len: int) -> list[EncodedExample]:
        out = []
        for i, ex in enumerate(examples):
            try:
                out.append(self.encode(ex, max_len))
            except FormattingError as exc:
                raise type(exc)(f"example {i}: {exc}") from exc
        return out
