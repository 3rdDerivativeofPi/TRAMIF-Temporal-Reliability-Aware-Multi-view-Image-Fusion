import os
from pathlib import Path

import numpy as np

from collections import Counter
from math import log2


"""
entropy_core
"""


def shannon_entropy(data: bytes) -> float:
    """Return byte-distribution entropy in bits, ranging from 0 to 8."""

    if not data:
        raise ValueError("Input data must not be empty.")

    counts = Counter(data) # how many times a byte appeared in current window
    total = len(data)
    entropy = 0.0

    for count in counts.values():
        probability = count / total
        entropy -= probability * log2(probability)

    return entropy
    # b bit can represent 2^b distinct bit patterns
    # -log2(p) to measure information in bits.
    # byte frequent to appear will give less info



def local_entropy_values(
    data: bytes,
    window_size: int = 256,
    stride: int = 128,
) -> list[float]:
    """Return normalized local entropy for each real byte offset.

    Average the normalized entropy of all windows covering an offset.
    Use only existing bytes in short or trailing windows.
    Stop after the first window that reaches the end of the input.
    """

    if not data:
        raise ValueError("Input data must not be empty.")

    if type(window_size) is not int or window_size <= 0:
        raise ValueError("window_size must be a positive integer.")

    if type(stride) is not int or not 1 <= stride <= window_size:
        raise ValueError("stride must be between 1 and window_size.")

    entropy_sums = [0.0] * len(data) # sum of bytes (in case multiple windows)
    coverage_counts = [0] * len(data) # how many windows cover this byte

    for start in range(0, len(data), stride):
        stop = min(start + window_size, len(data))
        window = data[start:stop]
        normalized_entropy = shannon_entropy(window) / 8.0

        for offset in range(start, stop):
            entropy_sums[offset] += normalized_entropy
            coverage_counts[offset] += 1

        if stop == len(data):
            break

    if any(count == 0 for count in coverage_counts):
        raise RuntimeError("Some byte offsets were not covered.")

    return [
        total / count
        for total, count in zip(entropy_sums, coverage_counts)
    ]


"""
entropy_stream
"""



class _BufferedInput:
    """Read a declared number of bytes with a bounded input buffer."""

    def __init__(self, stream, file_size, chunk_size):
        self.stream = stream
        self.remaining = file_size
        self.chunk_size = chunk_size
        self.buffer = b""
        self.position = 0

    def read_exact(self, count):
        output = bytearray()

        while len(output) < count:
            if self.position == len(self.buffer):
                requested = min(self.chunk_size, self.remaining)

                if requested == 0:
                    raise ValueError(
                        "Not enough bytes for the requested window."
                    )

                self.buffer = self.stream.read(requested)
                self.position = 0

                if not self.buffer:
                    raise ValueError(
                        "Input ended before the declared file size."
                    )

                if len(self.buffer) > requested:
                    raise ValueError(
                        "Stream returned more bytes than requested."
                    )

                self.remaining -= len(self.buffer)

            available = len(self.buffer) - self.position
            take = min(count - len(output), available)
            stop = self.position + take

            output.extend(self.buffer[self.position:stop])
            self.position = stop

        return bytes(output)

    def finish(self):
        if self.remaining != 0 or self.position != len(self.buffer):
            raise RuntimeError("Some declared input bytes were not consumed.")

        if self.stream.read(1):
            raise ValueError(
                "Input contains more than the declared file size."
            )


def iter_local_entropy(
    stream,
    file_size,
    window_size=256,
    stride=128,
    chunk_size=65536,
):
    """Yield finalized local entropy values in their original byte order.

    Each yielded block is a one-dimensional float64 NumPy array.
    Across all blocks, there is exactly one value per input byte.

    Values are normalized by 8 and averaged across covering windows.
    The first window reaching EOF is the last window.

    Consume the iterator completely to perform the final size check.
    Memory usage is bounded by chunk_size and window_size.
    """
    for name, value in (
        ("file_size", file_size),
        ("window_size", window_size),
        ("chunk_size", chunk_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    if type(stride) is not int or not 1 <= stride <= window_size:
        raise ValueError("stride must be between 1 and window_size.")

    reader = _BufferedInput(stream, file_size, chunk_size)
    window = reader.read_exact(min(window_size, file_size))

    entropy_sums = np.zeros(window_size, dtype=np.float64)
    coverage_counts = np.zeros(window_size, dtype=np.int64)
    start = 0

    while True:
        length = len(window)

        # Reuse the already-tested entropy definition.
        normalized_entropy = shannon_entropy(window) / 8.0
        entropy_sums[:length] += normalized_entropy
        coverage_counts[:length] += 1

        reaches_end = start + length == file_size

        # The next window starts at start + stride.
        # Positions before that point cannot receive another contribution.
        finalized = length if reaches_end else stride

        if (coverage_counts[:finalized] == 0).any():
            raise RuntimeError("An output position has no covering window.")

        # Division creates a separate array, safe to retain after yielding.
        values = (
            entropy_sums[:finalized]
            / coverage_counts[:finalized]
        )
        yield values

        if reaches_end:
            reader.finish()
            return

        # Retain only positions that overlap the next window.
        carry = length - stride

        entropy_sums[:carry] = entropy_sums[stride:length].copy()
        coverage_counts[:carry] = coverage_counts[stride:length].copy()

        entropy_sums[carry:] = 0.0
        coverage_counts[carry:] = 0

        start += stride
        new_count = min(stride, file_size - (start + carry))

        window = window[stride:] + reader.read_exact(new_count)


"""
entropy_image_stream
"""


ROW_WIDTH = 256
OUTPUT_SIZE = 64
VALUES_PER_COLUMN = ROW_WIDTH // OUTPUT_SIZE

WINDOW_SIZE = 256
STRIDE = 128

BUFFER_ROWS = 256
BUFFER_VALUES = BUFFER_ROWS * ROW_WIDTH


def _add_rows(
    values,
    valid_count,
    first_source_row,
    source_height,
    numerator,
    denominator,
):
    """Accumulate complete layout rows, including optional final padding."""
    source_rows = values.size // ROW_WIDTH

    if values.size % ROW_WIDTH != 0:
        raise ValueError("Expected complete layout rows.")

    if not 0 < valid_count <= values.size:
        raise ValueError("Invalid number of real values.")

    grouped = values.reshape(
        source_rows,
        OUTPUT_SIZE,
        VALUES_PER_COLUMN,
    )
    row_sums = grouped.sum(axis=2, dtype=np.float64)
    row_counts = np.full(
        row_sums.shape,
        VALUES_PER_COLUMN,
        dtype=np.int64,
    )

    if valid_count != values.size:
        valid_last_row = valid_count - (source_rows - 1) * ROW_WIDTH

        if not 1 <= valid_last_row < ROW_WIDTH:
            raise ValueError("Only the last row may contain padding.")

        column_starts = (
            np.arange(OUTPUT_SIZE, dtype=np.int64)
            * VALUES_PER_COLUMN
        )
        row_counts[-1] = np.clip(
            valid_last_row - column_starts,
            0,
            VALUES_PER_COLUMN,
        )

    first_output_row = (
        first_source_row * OUTPUT_SIZE
    ) // source_height

    last_output_row = (
        (first_source_row + source_rows) * OUTPUT_SIZE - 1
    ) // source_height

    for output_row in range(first_output_row, last_output_row + 1):
        top = output_row * source_height
        bottom = (output_row + 1) * source_height

        first_row = max(
            first_source_row,
            top // OUTPUT_SIZE,
        )
        stop_row = min(
            first_source_row + source_rows,
            (bottom + OUTPUT_SIZE - 1) // OUTPUT_SIZE,
        )

        row_indices = np.arange(
            first_row,
            stop_row,
            dtype=np.int64,
        )
        overlaps = (
            np.minimum(bottom, (row_indices + 1) * OUTPUT_SIZE)
            - np.maximum(top, row_indices * OUTPUT_SIZE)
        )

        local_start = first_row - first_source_row
        local_stop = stop_row - first_source_row
        weights = overlaps[:, None]

        # Along x, every output column covers four complete source cells.
        # Their common horizontal area factor cancels in the final ratio.
        numerator[output_row] += (
            row_sums[local_start:local_stop] * weights
        ).sum(axis=0, dtype=np.float64)

        denominator[output_row] += (
            row_counts[local_start:local_stop] * weights
        ).sum(axis=0, dtype=np.int64)


def stream_to_entropy_image(stream, file_size, chunk_size=65536):
    """Return a normalized float64 entropy image of shape (64, 64).

    Configuration:
    - entropy window: 256 bytes
    - stride: 128 bytes
    - source layout width: 256
    - resize: mask-aware area average
    - output range: [0, 1]

    Working storage does not grow with the total file size.
    """
    for name, value in (
        ("file_size", file_size),
        ("chunk_size", chunk_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    source_height = (file_size + ROW_WIDTH - 1) // ROW_WIDTH

    # Protect scaled coordinates and integer area calculations.
    if source_height > np.iinfo(np.int64).max // (2 * OUTPUT_SIZE):
        raise ValueError("Input exceeds the coordinate limit.")

    numerator = np.zeros(
        (OUTPUT_SIZE, OUTPUT_SIZE),
        dtype=np.float64,
    )
    denominator = np.zeros(
        (OUTPUT_SIZE, OUTPUT_SIZE),
        dtype=np.int64,
    )

    buffer = np.empty(BUFFER_VALUES, dtype=np.float64)
    filled = 0
    received = 0
    processed_rows = 0

    blocks = iter_local_entropy(
        stream,
        file_size=file_size,
        window_size=WINDOW_SIZE,
        stride=STRIDE,
        chunk_size=chunk_size,
    )

    # Consume the iterator completely, including its final input-size check.
    for block in blocks:
        received += block.size
        position = 0

        while position < block.size:
            take = min(BUFFER_VALUES - filled, block.size - position)
            buffer[filled:filled + take] = block[position:position + take]

            filled += take
            position += take

            if filled == BUFFER_VALUES:
                _add_rows(
                    values=buffer,
                    valid_count=filled,
                    first_source_row=processed_rows,
                    source_height=source_height,
                    numerator=numerator,
                    denominator=denominator,
                )
                processed_rows += BUFFER_ROWS
                filled = 0

    if received != file_size:
        raise RuntimeError("Expected one entropy value per real byte.")

    if filled:
        final_rows = (filled + ROW_WIDTH - 1) // ROW_WIDTH
        padded_count = final_rows * ROW_WIDTH

        # Padding contributes neither values nor valid area.
        buffer[filled:padded_count] = 0.0

        _add_rows(
            values=buffer[:padded_count],
            valid_count=filled,
            first_source_row=processed_rows,
            source_height=source_height,
            numerator=numerator,
            denominator=denominator,
        )
        processed_rows += final_rows

    if processed_rows != source_height:
        raise RuntimeError("Unexpected number of layout rows.")

    image = np.zeros_like(numerator)
    np.divide(
        numerator,
        denominator,
        out=image,
        where=denominator > 0,
    )

    if not np.isfinite(image).all():
        raise RuntimeError("Entropy image contains non-finite values.")

    if (image < 0).any() or (image > 1).any():
        raise RuntimeError("Entropy image is outside [0, 1].")

    return image


def file_to_entropy_image(path, chunk_size=65536):
    """Read a binary as data and return its entropy image."""
    path = Path(path)

    with path.open("rb") as file:
        before = os.fstat(file.fileno())

        image = stream_to_entropy_image(
            file,
            file_size=before.st_size,
            chunk_size=chunk_size,
        )

        after = os.fstat(file.fileno())

        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            raise RuntimeError("Input file changed during processing.")

    return image