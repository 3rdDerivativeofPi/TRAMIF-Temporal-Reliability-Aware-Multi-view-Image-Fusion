"""Generate and save all three views for one binary file.

Place this file beside raw_byte_main.py, entropy_image_main.py and sbsmi_main.py.
Requires NumPy and Pillow.

Command line:
    python generate_views.py sample.exe output/sample

From a pipeline:
    paths = generate_views("sample.exe", "output/sample")
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

if __package__:
    from .raw_byte_main import file_to_raw_byte
    from .entropy_image_main import file_to_entropy_image
    from .sbsmi_main import file_to_sbsmi
else:
    from raw_byte_main import file_to_raw_byte
    from entropy_image_main import file_to_entropy_image
    from sbsmi_main import file_to_sbsmi


def generate_views(input_path, output_dir, chunk_size=65536):
    """Return saved paths for the raw_byte, entropy and sbsmi views.

    Use a separate output directory for each sample. Repeating a call replaces
    its three output files. Raw byte and entropy keep their float64 values in
    NPY files; SBSMI is saved as a uint8 grayscale PNG.

    Errors propagate to the calling pipeline. A failed save may leave an
    incomplete output set, so only record success after this function returns.
    Retrying recomputes and replaces all three views.
    """
    input_path = Path(input_path).resolve(strict=True)
    output_dir = Path(output_dir).resolve()
    outputs = {
        "raw_byte": output_dir / "raw_byte.npy",
        "entropy": output_dir / "entropy.npy",
        "sbsmi": output_dir / "sbsmi.png",
    }

    if input_path in [path.resolve() for path in outputs.values()]:
        raise ValueError("An output path would overwrite the input file.")

    # Generate all three views before writing any output files.
    before = input_path.stat()
    raw_byte = file_to_raw_byte(input_path, chunk_size=chunk_size)
    entropy = file_to_entropy_image(input_path, chunk_size=chunk_size)
    sbsmi = file_to_sbsmi(input_path, bit_num=6, chunk_size=chunk_size)
    after = input_path.stat()

    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Input file changed while generating the views.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write complete temporary files, then replace each destination file.
    with TemporaryDirectory(prefix=".views-", dir=output_dir) as temporary_dir:
        staging = Path(temporary_dir)
        np.save(staging / "raw_byte.npy", raw_byte, allow_pickle=False)
        np.save(staging / "entropy.npy", entropy, allow_pickle=False)
        Image.fromarray(sbsmi).save(staging / "sbsmi.png")

        for destination in outputs.values():
            (staging / destination.name).replace(destination)

    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="Generate raw-byte, entropy and SBSMI views for one file."
    )
    parser.add_argument("input_path", help="Path to the original binary file.")
    parser.add_argument(
        "output_dir", help="Output directory for this sample; existing views are replaced."
    )
    args = parser.parse_args()
    outputs = generate_views(args.input_path, args.output_dir)

    for view, path in outputs.items():
        print(f"{view}: {path}")


if __name__ == "__main__":
    main()
