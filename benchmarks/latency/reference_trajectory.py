"""One native BLC-K5 trajectory with two zero-parameter output readouts.

``merged_probabilities`` exactly follows upstream MDiff: each round replaces
only slots that were still MASK before that round. ``terminal_probabilities``
is the complete 26-slot probability tensor already produced by the last round
that actually executed.  The second readout adds no decoder call, parameter,
training operation, proposal normalization, or remasking operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

SLOTS = 26
CLASSES = 95
MASK_ID = 95
REQUESTED_STEPS = 5


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


@dataclass
class NativeDualReadout:
    merged_probabilities: Any
    terminal_probabilities: Any
    final_state: Any
    call_labels: Tuple[int, ...]
    call_inputs: Tuple[Any, ...]
    requested_steps: int
    block_size: int

    @property
    def actual_calls(self) -> int:
        return len(self.call_labels)


def _validate(decoder: Any, memory: Any) -> None:
    require(not decoder.training, "native BLC requires eval mode")
    require(bool(decoder.semiar), "decoder is not in native semi-AR mode")
    require(int(decoder.max_len) + 1 == SLOTS, "slot ABI drift")
    require(int(decoder.mask_token_id) == MASK_ID, "MASK ABI drift")
    require(int(decoder.tgt_word_prj.out_features) == CLASSES, "class ABI drift")
    require(float(decoder.temperature) == 1.0, "temperature drift")
    require(int(memory.shape[0]) > 0, "empty memory batch")


def native_blc_k5_dual_readout(
    decoder: Any,
    memory: Any,
    *,
    record_inputs: bool = False,
) -> NativeDualReadout:
    """Replay upstream native BLC-K5 once and expose merge plus last-round P.

    The control flow and state update intentionally mirror
    ``MDiffDecoder.forward_semi_autoregressive_decoding``.  In particular, its
    one-round delayed early exit is preserved, so terminal means the last
    *actual* round rather than unconditionally step four.
    """

    import torch
    import torch.nn.functional as F

    _validate(decoder, memory)
    batch = int(memory.shape[0])
    noisy = torch.full(
        (batch, SLOTS), MASK_ID, dtype=torch.int64, device=memory.device
    )
    masked_previous = torch.full_like(noisy, True, dtype=torch.bool)
    block_size = SLOTS // REQUESTED_STEPS
    flag_exit = False
    merged = None
    terminal = None
    labels = []
    inputs = []
    original_steps = int(decoder.sampler_step)
    try:
        # Keep the decoder's complete runtime state identical to an upstream
        # ``sampler_step=5`` call, even if a future forward_decoding consults
        # this attribute internally.
        decoder.sampler_step = REQUESTED_STEPS
        for step_i in range(REQUESTED_STEPS):
            labels.append(int(step_i))
            if record_inputs:
                inputs.append(noisy.detach().clone())
            hidden = decoder.forward_decoding(memory, noisy, step_i=step_i)
            predicted = F.softmax(
                decoder.tgt_word_prj(hidden) / float(decoder.temperature), dim=-1
            )
            terminal = predicted
            if step_i == 0:
                merged = predicted.clone()
            else:
                merged[masked_previous] = predicted[masked_previous]

            confidence, indices = predicted.max(dim=-1)
            after_eos = decoder.get_masked_indice_after_eos(indices)
            block_valid = torch.full_like(masked_previous, False, dtype=torch.bool)
            if step_i <= 2:
                if REQUESTED_STEPS > 2:
                    block_valid[:, : block_size * (step_i + 1)] = True
                else:  # Kept for exact structural correspondence with upstream.
                    block_valid = ~block_valid
            elif step_i >= REQUESTED_STEPS - 2:
                block_valid[:, block_size * (step_i - 1) :] = True
            else:
                block_valid[:, block_size * (step_i - 1) : block_size * (step_i + 1)] = True

            valid = masked_previous & ~after_eos & block_valid
            weighted = confidence * valid.to(confidence.dtype)
            average = weighted.sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True)
            commit = weighted.gt(average) & valid
            noisy[commit] = indices[commit]
            masked_previous = noisy.eq(MASK_ID)
            masked_valid = masked_previous & ~after_eos
            if flag_exit:
                break
            if bool((masked_valid.sum(dim=-1) <= 1).all().item()):
                flag_exit = True
    finally:
        decoder.sampler_step = original_steps

    require(merged is not None and terminal is not None, "native trajectory produced no output")
    expected = (batch, SLOTS, CLASSES)
    require(tuple(merged.shape) == expected, "merged output ABI drift")
    require(tuple(terminal.shape) == expected, "terminal output ABI drift")
    require(bool(merged.isfinite().all().item()), "merged output is non-finite")
    require(bool(terminal.isfinite().all().item()), "terminal output is non-finite")
    require(tuple(labels) == tuple(range(len(labels))), "native call labels drift")
    require(1 <= len(labels) <= REQUESTED_STEPS, "native actual call count drift")
    require(merged.data_ptr() != terminal.data_ptr(), "readout tensors unexpectedly alias")
    return NativeDualReadout(
        merged_probabilities=merged,
        terminal_probabilities=terminal,
        final_state=noisy.detach(),
        call_labels=tuple(labels),
        call_inputs=tuple(inputs),
        requested_steps=REQUESTED_STEPS,
        block_size=block_size,
    )


def direct_upstream_native_k5(decoder: Any, memory: Any) -> Any:
    """Call untouched upstream ``decoder.forward`` at sampler_step=5."""

    _validate(decoder, memory)
    original = int(decoder.sampler_step)
    try:
        decoder.sampler_step = REQUESTED_STEPS
        return decoder(memory)
    finally:
        decoder.sampler_step = original
