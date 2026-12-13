import os
from pathlib import Path

import numpy as np


ROW_WIDTH = 256


def _read_row_blocks(stream, file_size, chunk_size = 65536):
  pending = bytearray()
  remaining = file_size

  while remaining > 0:
    requested = min(chunk_size, remaining)
    chunk = stream.read(requested)
    # read requested byte from stream
  
    if not chunk:
      raise ValueError("Input ended before declared file size")
    if len(chunk) > requested:
      raise ValueError("Stream returned more bytes than requested")
  
    remaining -= len(chunk)
    pending.extend(chunk)
    # append chunk to right of pending

    full_rows = len(pending) // ROW_WIDTH
    complete_bytes = full_rows * ROW_WIDTH

    if full_rows > 0:
      block = bytes(pending[:complete_bytes]) # copy bytes in completed rolls
      del pending[:complete_bytes]
      yield block, complete_bytes

  # having read enough file_size byte
  if stream.read(1):
    raise ValueError("Input contains more than the declared file size")
  
  if pending:
    valid_bytes = len(pending)
    padding_bytes = ROW_WIDTH - valid_bytes
    padded_row = bytes(pending) + bytes(padding_bytes)
    yield padded_row, valid_bytes


