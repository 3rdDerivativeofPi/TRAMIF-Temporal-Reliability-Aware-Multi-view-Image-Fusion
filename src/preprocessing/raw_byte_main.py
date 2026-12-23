# Read the file in blocks so the entire file does not need to fit in memory.
# For each output row, find the source rows that overlap it.
# A source row contributes more when a larger part of it overlaps the output row.
# Accumulate the weighted byte sums and valid-byte counts separately.
# After all blocks are processed, divide the sums by the counts to get
# the average byte value of each output pixel.

import os
from pathlib import Path

import numpy as np


ROW_WIDTH = 256
OUTPUT_SIZE = 64
BYTES_PER_OUTPUT_COLUMN = ROW_WIDTH // OUTPUT_SIZE


def _accumulate_block(
    block,
    valid_bytes,
    first_source_row, # index of first row in block
    source_height, # total row of entire file (count pad row)
    numerator,
    denominator,
):
    """Add complete source rows, including an optional padded final row."""
    if len(block) % ROW_WIDTH != 0:
        raise ValueError("Block must contain complete source rows.")

    source_rows = len(block) // ROW_WIDTH

    values = np.frombuffer(block, dtype=np.uint8)
    values = values.reshape(
        source_rows,
        OUTPUT_SIZE,
        BYTES_PER_OUTPUT_COLUMN,
    ) # divide each row to 64 groups (4 continous bytes) for resizing

    row_sums = values.sum(axis=2, dtype=np.int64)

    row_counts = np.full(
        row_sums.shape,
        BYTES_PER_OUTPUT_COLUMN,
        dtype=np.int64,
    ) # create an array and fill them with 4 (last row will be edited if theres padded bytes)

    if valid_bytes != len(block):
        valid_in_last_row = valid_bytes - (
            source_rows - 1
        ) * ROW_WIDTH
        # calc valid bytes in last row

        if not 1 <= valid_in_last_row < ROW_WIDTH:
            raise ValueError("padding may only exists in final row")

        column_starts = (
            np.arange(OUTPUT_SIZE, dtype=np.int64)
            * BYTES_PER_OUTPUT_COLUMN
        ) # starting position of every 4-byte groups in last row

        row_counts[-1] = np.clip(
            valid_in_last_row - column_starts,
            0,
            BYTES_PER_OUTPUT_COLUMN,
        ) # min 0, max 4.


    first_output_row = (
        first_source_row * OUTPUT_SIZE
    ) // source_height
    last_output_row = (
        (first_source_row + source_rows) * OUTPUT_SIZE - 1
    ) // source_height
    # get first and last output row (converted to output size)

    for output_row in range(
        first_output_row,
        last_output_row + 1,
    ):
        top = output_row * source_height
        bottom = (output_row + 1) * source_height
        # top, bot of row scaled up

        first_row = max(
            first_source_row,
            top // OUTPUT_SIZE,
        )
        stop_row = min(
            first_source_row + source_rows,
            (bottom + OUTPUT_SIZE - 1) // OUTPUT_SIZE,
        )
        # scale down to find rows in source that overlap this output row.

        row_indices = np.arange(
            first_row,
            stop_row, # -1
            dtype=np.int64,
        )

        overlap = (
            np.minimum(bottom, (row_indices + 1) * OUTPUT_SIZE) # overlap end
            - np.maximum(top, row_indices * OUTPUT_SIZE) # overlap begin
        ) # measure how much each source row falls inside output row

        local_start = first_row - first_source_row
        local_stop = stop_row - first_source_row
        weights = overlap[:, None]

        numerator[output_row] += (
            row_sums[local_start:local_stop] * weights
        ).sum(axis=0, dtype=np.int64)
        # total byte (multiply weight)

        denominator[output_row] += (
            row_counts[local_start:local_stop] * weights
        ).sum(axis=0, dtype=np.int64)
        # total valid byte (multiply weight)


def stream_to_raw_byte(
    stream,
    file_size,
    chunk_size=65536,
):
    """Return a normalized float64 raw-byte image of shape (64, 64).

    The stream must start at the first byte of the input and contain
    exactly file_size bytes. Working arrays are bounded by chunk_size
    and the fixed output dimensions.
    """
    if type(file_size) is not int or file_size <= 0:
        raise ValueError("file_size must be a positive integer.")

    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    source_height = (
        file_size + ROW_WIDTH - 1
    ) // ROW_WIDTH

    # Ensure that the integer weighted sums cannot overflow.
    maximum_row_sum = 255 * BYTES_PER_OUTPUT_COLUMN

    if source_height > np.iinfo(np.int64).max // maximum_row_sum:
        raise ValueError("Input exceeds the integer accumulator limit.")

    numerator = np.zeros(
        (OUTPUT_SIZE, OUTPUT_SIZE),
        dtype=np.int64,
    )
    denominator = np.zeros_like(numerator)

    pending = bytearray() # bytes waiting to be processed
    remaining = file_size
    processed_rows = 0

    while remaining:
        requested = min(chunk_size, remaining)
        chunk = stream.read(requested) # read requested byte from stream

        if not chunk:
            raise ValueError("Input ended before the declared file size (missing bytes)")

        if len(chunk) > requested:
            raise ValueError("Stream returned more bytes than requested")

        remaining -= len(chunk)
        pending.extend(chunk) # append chunk to right of pending

        complete_bytes = (
            len(pending) // ROW_WIDTH
        ) * ROW_WIDTH

        if complete_bytes:
            block = bytes(pending[:complete_bytes]) # copy bytes in completed rolls
            del pending[:complete_bytes]

            _accumulate_block(
                block=block,
                valid_bytes=complete_bytes,
                first_source_row=processed_rows,
                source_height=source_height,
                numerator=numerator,
                denominator=denominator,
            )

            processed_rows += complete_bytes // ROW_WIDTH

    if stream.read(1):
        raise ValueError("there are still bytes remain after reading declared file size")

    if pending:
        valid_bytes = len(pending)
        block = bytes(pending).ljust(ROW_WIDTH, b"\x00")

        _accumulate_block(
            block=block,
            valid_bytes=valid_bytes,
            first_source_row=processed_rows,
            source_height=source_height,
            numerator=numerator,
            denominator=denominator,
        )
        # return a block contain all (may include padded) rows, and number of valid (actual) bytes

        processed_rows += 1

    if processed_rows != source_height:
        raise RuntimeError("Unexpected number of processed source rows.")

    image = np.zeros(
        (OUTPUT_SIZE, OUTPUT_SIZE),
        dtype=np.float64,
    )

    # pixel with no valid bytes remain zero
    np.divide(
        numerator,
        denominator,
        out=image,
        where=denominator > 0,
    )
    image /= 255.0

    return image


def file_to_raw_byte(path, chunk_size=65536):
    """Read a binary as data and return its normalized raw-byte image."""
    path = Path(path)

    with path.open("rb") as file:
        before = os.fstat(file.fileno())

        image = stream_to_raw_byte(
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