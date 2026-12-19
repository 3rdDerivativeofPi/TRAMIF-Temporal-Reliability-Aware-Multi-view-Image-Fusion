"""Tạo ảnh raw byte 64×64. Bắt đầu đọc từ hàm stream_to_raw_byte()."""

import os
from pathlib import Path

import numpy as np


ROW_WIDTH = 256
OUTPUT_SIZE = 64
BYTES_PER_OUTPUT_COLUMN = ROW_WIDTH // OUTPUT_SIZE # for resizing



def _read_row_blocks(stream, file_size, chunk_size=65536):
    pending = bytearray() # bytes waiting to be processed
    remaining = file_size

    while remaining > 0:
        requested = min(chunk_size, remaining)
        chunk = stream.read(requested)
        # read requested byte from stream

        if not chunk:
            raise ValueError("Input ended before the declared file size.")
        if len(chunk) > requested:
            raise ValueError("Stream returned more bytes than requested.")

        remaining -= len(chunk)
        pending.extend(chunk)
        # append chunk to right of pending

        full_rows = len(pending) // ROW_WIDTH
        complete_bytes = full_rows * ROW_WIDTH

        if full_rows > 0:
            block = bytes(pending[:complete_bytes])  # copy bytes in completed rolls
            del pending[:complete_bytes]
            yield block, complete_bytes

    # having read enough file_size byte
    if stream.read(1):
        raise ValueError("Input contains more than the declared file size.")

    if pending:
        valid_bytes = len(pending)
        padding_bytes = ROW_WIDTH - valid_bytes
        padded_row = bytes(pending) + bytes(padding_bytes)
        yield padded_row, valid_bytes
        # return a block contain all (may include padded) rows, and number of valid (actual) bytes


def _accumulate_block(
    block,
    valid_bytes,
    first_source_row,  # index of first row in block
    source_height,  # total row of entire file (count pad row)
    weighted_sums,
    valid_areas,
):
    rows_in_block = len(block) // ROW_WIDTH
    byte_values = np.frombuffer(block, dtype=np.uint8)  # read bytes

    byte_groups = byte_values.reshape(
        rows_in_block, OUTPUT_SIZE, BYTES_PER_OUTPUT_COLUMN,
    )  # divide each row to 64 groups (4 continous bytes) for resizing

    group_sums = byte_groups.sum(axis=2, dtype=np.int64)  # sum bytes value for each group
    group_counts = np.full_like(group_sums, BYTES_PER_OUTPUT_COLUMN)  # write 4 into each group

    if valid_bytes < len(block): # if block have no padding, skip
        valid_in_last_row = valid_bytes - (rows_in_block - 1) * ROW_WIDTH
        # all rows before the last row contains real bytes

        full_groups = valid_in_last_row // BYTES_PER_OUTPUT_COLUMN  # full group in last row
        leftover_bytes = valid_in_last_row % BYTES_PER_OUTPUT_COLUMN  # leftover valid bytes to put in last group

        group_counts[-1, full_groups:] = 0
        group_counts[-1, full_groups] = leftover_bytes
        # keep 4 for full groups, last group = leftover_byte


    source_rows = first_source_row + np.arange(rows_in_block, dtype=np.int64) # indices of all rows in this block
    source_tops = source_rows * OUTPUT_SIZE # top bound of block
    source_bottoms = source_tops + OUTPUT_SIZE # bottom bound of block

    for output_row in range(OUTPUT_SIZE):
        output_top = output_row * source_height
        output_bottom = output_top + source_height
        # find top and bot bound of curr output_row
        # each output row has height source_height
        
        overlap_tops = np.maximum(source_tops, output_top)
        overlap_bottoms = np.minimum(source_bottoms, output_bottom)
        # find where each rows overlap

        overlap_heights = np.maximum(overlap_bottoms - overlap_tops, 0)
        # if negative: means no overlap => use 0

        contributing_rows = overlap_heights > 0
        if not contributing_rows.any():
            continue
        # select source rows with positive overlap, skip if not overlap

        row_weights = overlap_heights[contributing_rows, None]
        # selected heights is a column array, each height will multiply all 64 groups of its source row.

        weighted_values = group_sums[contributing_rows] * row_weights
        weighted_counts = group_counts[contributing_rows] * row_weights
        # multiply byte sums by the weight of the overlapping part
        # multiply valid-byte counts by the weight of the overlapping part

        weighted_sums[output_row] += weighted_values.sum(axis=0)
        valid_areas[output_row] += weighted_counts.sum(axis=0)
        # Sum across the selected source rows, keeping 64 separate columns.
        # Add this block's results to the current output row.


def stream_to_raw_byte(stream, file_size, chunk_size=65536):
    """Read file_size byte from stream and return float64 image with value in [0,1]"""
    if type(file_size) is not int or file_size <= 0:
        raise ValueError("file_size must be positive")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    # 256 bytes per row (except last row)
    source_height = (file_size + ROW_WIDTH - 1) // ROW_WIDTH
    max_group_sum = 255 * BYTES_PER_OUTPUT_COLUMN
    if source_height > np.iinfo(np.int64).max // max_group_sum:
        raise ValueError("input exceeds int64 limit")

    # 64x64 full 0 table to calc pixel
    weighted_sums = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.int64)
    valid_areas = np.zeros_like(weighted_sums)

    first_source_row = 0
    for block, valid_bytes in _read_row_blocks(stream, file_size, chunk_size):
        _accumulate_block(
            block, valid_bytes, first_source_row, source_height,
            weighted_sums, valid_areas,
        )
        rows_in_block = len(block) // ROW_WIDTH
        first_source_row += rows_in_block

    if first_source_row != source_height:
        raise RuntimeError("Unexpected number of processed source rows.")

    # Chỉ lấy trung bình tại pixel có byte thật. Pixel hoàn toàn trống giữ giá trị 0.
    image = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.float64)
    np.divide(weighted_sums, valid_areas, out=image, where=valid_areas > 0)
    image /= 255.0
    return image


def file_to_raw_byte(path, chunk_size=65536):
    """Mở file theo đường dẫn rồi chuyển stream cho hàm tạo ảnh."""
    with Path(path).open("rb") as source:
        before = os.fstat(source.fileno())
        image = stream_to_raw_byte(source, file_size=before.st_size, chunk_size=chunk_size)
        after = os.fstat(source.fileno())

        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise RuntimeError("Input file changed during processing.")
    return image
