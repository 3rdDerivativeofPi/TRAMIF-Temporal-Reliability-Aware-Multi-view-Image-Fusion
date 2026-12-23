"""Generate and save all three views for one binary file or a whole folder.

Place this file beside raw_byte_main.py, entropy_image_main.py and sbsmi_main.py.
Requires NumPy and Pillow.

Command line:
    python generate_views.py sample.exe output
    python generate_views.py binaries output

From a pipeline:
    paths = generate_views("sample.exe", "output")
    records = generate_folder("binaries", "output")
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

    Save into rawbyte/, entropy/ and sbsmi/ under output_dir. Remove the last
    input extension, then append .npy or .png, e.g. rawbyte/sample.npy.
    Repeating a call replaces that sample's three output files. Raw byte and
    entropy keep their float64 values; SBSMI is a uint8 grayscale PNG.

    Errors propagate to the calling pipeline. A failed save may leave an
    incomplete output set, so only record success after this function returns.
    Retrying recomputes and replaces all three views.
    """
    input_path = Path(input_path)
    filename = input_path.stem
    input_path = input_path.resolve(strict=True)
    output_dir = Path(output_dir).resolve()
    outputs = {
        "raw_byte": output_dir / "rawbyte" / f"{filename}.npy",
        "entropy": output_dir / "entropy" / f"{filename}.npy",
        "sbsmi": output_dir / "sbsmi" / f"{filename}.png",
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

        for view, destination in outputs.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staging / f"{view}{destination.suffix}").replace(destination)

    return outputs


def generate_folder(input_dir, output_dir, chunk_size=65536):
    """Process all files recursively, returning one status record per sample.

    Collect every sample into three flat folders: rawbyte, entropy and sbsmi.
    For example, binaries/family/a.exe becomes rawbyte/a.npy,
    entropy/a.npy and sbsmi/a.png under output_dir.
    Repeating a run replaces the views. Reject duplicate output names before
    processing, including names differing only by case, to prevent overwrites.

    An output directory inside the input tree is excluded from the file list.
    The output root must not be the input directory or an ancestor of it.
    Put only the binary samples to process in the input tree; all files qualify.
    """
    input_dir = Path(input_dir).resolve(strict=True)
    output_dir = Path(output_dir).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Expected an input directory: {input_dir}")
    if input_dir.is_relative_to(output_dir):
        raise ValueError("Output root must not be the input directory or contain it.")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    # Take the file list before generating outputs, excluding the output tree.
    files = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and not path.resolve().is_relative_to(output_dir)
    )
    if not files:
        raise ValueError(f"No input files found in {input_dir}")

    # Output names must be unique after removing the last input extension.
    filenames = {}
    for path in files:
        key = path.stem.casefold()
        if key in filenames:
            raise ValueError(
                f"Duplicate output name '{path.stem}': {filenames[key]} and {path}. "
                "Rename one input file to avoid overwriting its views."
            )
        filenames[key] = path

    records = []
    for index, input_path in enumerate(files, start=1):
        relative_path = input_path.relative_to(input_dir)
        record = {
            "input_path": input_path,
            "output_dir": output_dir,
            "status": "success",
            "outputs": {},
            "error": "",
        }
        print(f"[{index}/{len(files)}] START {relative_path}", flush=True)
        try:
            record["outputs"] = generate_views(input_path, output_dir, chunk_size)
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  FAILED: {record['error']}", flush=True)
        else:
            print(f"  OK: {input_path.name}", flush=True)
        records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Generate raw-byte, entropy and SBSMI views for a file or folder."
    )
    parser.add_argument("input_path", help="Binary file or folder of binary samples.")
    parser.add_argument(
        "output_dir", help="Output directory; existing views are replaced."
    )
    args = parser.parse_args()
    if Path(args.input_path).is_dir():
        records = generate_folder(args.input_path, args.output_dir)
        failed = sum(record["status"] == "failed" for record in records)
        print(f"Completed: {len(records) - failed} succeeded, {failed} failed.")
        return 1 if failed else 0

    outputs = generate_views(args.input_path, args.output_dir)

    for view, path in outputs.items():
        print(f"{view}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
