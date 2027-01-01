"""Streaming SBSMI generation for one binary input."""

from pathlib import Path

import numpy as np

# number of bits in a byte must be between 1 and 8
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
    state_mask = (1 << bit_num) - 1 # create mask to keep bit_num bits (binary)

    while chunk := b_input_strm.read(chunk_size):
        # Read the file in chunks.
        for byte in chunk:
            bit_buffer = (bit_buffer << 8) | byte
            bit_count += 8
            # Append this byte to the right of any leftover bits.

            while bit_count >= bit_num:
                remaining_bits = bit_count - bit_num

                # Emit one state from the first bit_num bits.
                yield (bit_buffer >> remaining_bits) & state_mask

                # Remove the emitted bits and keep the leftover bits.
                bit_buffer &= (1 << remaining_bits) - 1
                bit_count = remaining_bits

    if bit_count > 0:
        # Treat the leftover bits as a state with leading zeros.
        # For example, 101 is interpreted as 000101 when bit_num is 6.
        yield bit_buffer


def stream_to_sbsmi(stream, bit_num: int = 6, chunk_size: int = 65536) -> np.ndarray:
    """Count state transitions, normalize each row, and quantize to uint8."""
    _check_bit_num(bit_num)
    _check_chunk_size(chunk_size)

    n_states = 1 << bit_num # 2**bit_num possible states (64 when bit_num is 6)
    counts = np.zeros((n_states, n_states), dtype=np.uint64) # transition count matrix (already 64x64, no resize needed)
    previous_state = None

    for state in iterate_lbit_states(stream, bit_num, chunk_size):
        if previous_state is not None:
            # Count transition from previous_state (row) to current state (column).
            counts[previous_state, state] += 1
        previous_state = state

    if previous_state is None:
        raise ValueError("Cannot construct SBSMI from empty input.")

    probabilities = np.zeros((n_states, n_states), dtype=np.float64)
    for row in range(n_states):
        row_total = counts[row].sum()
        if row_total > 0:
            # Normalize row counts into transition probabilities in [0, 1]; rows with 0 transitions stay zero.
            probabilities[row] = counts[row] / row_total

    # Quantize probabilities to 8-bit grayscale pixel values [0, 255].
    return np.floor(probabilities * 255).astype(np.uint8)


def file_to_sbsmi(path: str | Path, bit_num: int = 6, chunk_size: int = 65536) -> np.ndarray:
    """Read one ordinary binary file."""
    # Open the binary file as a stream; file_size is not needed upfront since SBSMI counts transitions directly.
    with Path(path).open("rb") as stream:
        return stream_to_sbsmi(stream, bit_num, chunk_size)

