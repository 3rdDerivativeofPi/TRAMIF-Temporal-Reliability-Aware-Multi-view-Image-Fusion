"""Streaming SBSMI generation for one binary input."""

from pathlib import Path

import numpy as np


def _check_bit_num(bit_num: int) -> None:
    if isinstance(bit_num, bool) or not isinstance(bit_num, int) or not 1 <= bit_num <= 8:
        raise ValueError("bit_num must be an integer from 1 to 8.")


def _check_chunk_size(chunk_size: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")


def iterate_lbit_states(b_input_strm, bit_num: int = 6, chunk_size: int = 65536):
    """Yield non-overlapping states, MSB first, across byte/chunk boundaries."""
    _check_bit_num(bit_num)
    _check_chunk_size(chunk_size)

    bit_buffer = 0
    bit_count = 0
    state_mask = (1 << bit_num) - 1

    while chunk := b_input_strm.read(chunk_size):
        for byte in chunk:
            bit_buffer = (bit_buffer << 8) | byte
            bit_count += 8

            while bit_count >= bit_num:
                remaining_bits = bit_count - bit_num
                yield (bit_buffer >> remaining_bits) & state_mask
                bit_buffer &= (1 << remaining_bits) - 1
                bit_count = remaining_bits

    # Pad missing HIGH-order bits: tail 101 becomes 000101, not 101000.
    if bit_count > 0:
        yield bit_buffer


def stream_to_sbsmi(stream, bit_num: int = 6, chunk_size: int = 65536) -> np.ndarray:
    """Count state transitions, normalize each row, and quantize to uint8."""
    _check_bit_num(bit_num)
    _check_chunk_size(chunk_size)

    n_states = 1 << bit_num
    counts = np.zeros((n_states, n_states), dtype=np.uint64)
    previous_state = None

    for state in iterate_lbit_states(stream, bit_num, chunk_size):
        if previous_state is not None:
            counts[previous_state, state] += 1
        previous_state = state

    if previous_state is None:
        raise ValueError("Cannot construct SBSMI from empty input.")

    probabilities = np.zeros((n_states, n_states), dtype=np.float64)
    for row in range(n_states):
        row_total = counts[row].sum()
        if row_total > 0:
            probabilities[row] = counts[row] / row_total

    return np.floor(probabilities * 255).astype(np.uint8)


def file_to_sbsmi(path: str | Path, bit_num: int = 6, chunk_size: int = 65536) -> np.ndarray:
    """Read one ordinary binary file."""
    with Path(path).open("rb") as stream:
        return stream_to_sbsmi(stream, bit_num, chunk_size)

