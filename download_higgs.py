import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


HIGGS_URL = "https://mlphysics.ics.uci.edu/data/higgs/HIGGS.h5"
FILE_BYTES = 1_276_002_144
FILE_ETAG = '"4c0e3f60-5442f5b0ddc9c"'
# Verified from the HDF5 metadata for this exact version of the UCI file.
ARRAYS = {"features": (2_144, 28), "targets": (1_232_002_144, 1)}
BLOCKS = [(0, 120_000), (5_200_000, 120_000), (10_380_000, 120_000), (10_900_000, 100_000)]


def fetch_array(directory, row_start, rows, name):
    base, columns = ARRAYS[name]
    first_byte = base + row_start * columns * 4
    byte_count = rows * columns * 4
    last_byte = first_byte + byte_count - 1
    raw_path = directory / f"{name}_{row_start}.bin"
    headers_path = raw_path.with_suffix(".headers")
    def valid():
        if not raw_path.is_file() or not headers_path.is_file() or raw_path.stat().st_size != byte_count:
            return False
        headers = headers_path.read_text(encoding="latin-1")
        content_range = f"bytes {first_byte}-{last_byte}/{FILE_BYTES}"
        return bool(re.search(r"^Content-Range:\s*" + re.escape(content_range) + r"\s*$", headers, re.I | re.M)
                    and re.search(r"^ETag:\s*" + re.escape(FILE_ETAG) + r"\s*$", headers, re.I | re.M))

    if not valid():
        subprocess.run([
            "curl.exe", "--fail", "--location", "--retry", "2", "--silent", "--show-error",
            "--connect-timeout", "25", "--max-time", "300", "--range", f"{first_byte}-{last_byte}",
            "--dump-header", str(headers_path), "--output", str(raw_path), HIGGS_URL,
        ], check=True)
    if not valid():
        raise ValueError(f"Unexpected HDF5 version or byte range for {raw_path.name}.")
    print(f"Verified {name} rows {row_start:,} through {row_start + rows - 1:,}.", flush=True)
    return np.fromfile(raw_path, dtype="<f4").reshape(rows, columns)


def main():
    parser = argparse.ArgumentParser(description="Download verified row blocks from the official UCI HIGGS HDF5.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        jobs = [
            [executor.submit(fetch_array, args.directory, start, rows, name) for name in ("targets", "features")]
            for start, rows in BLOCKS
        ]
        blocks = [np.column_stack([job.result() for job in pair]) for pair in jobs]

    candidate = np.concatenate(blocks[:-1])
    test = blocks[-1]
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(candidate))
    splits = {"pool": candidate[indices[30_000:]], "val": candidate[indices[:30_000]], "test": test}
    for name, split in splits.items():
        if not np.isfinite(split).all() or not np.array_equal(np.unique(split[:, 0]), [0, 1]):
            raise ValueError(f"Invalid data in split {name}.")
    output = args.directory / "higgs_thi_nghiem.npz"
    np.savez(output, **splits)
    metadata = {
        "data_url": HIGGS_URL,
        "etag": FILE_ETAG,
        "source_blocks_start_and_count_zero_based": BLOCKS,
        "validation_seed": 42,
        "sha256_npz": hashlib.sha256(output.read_bytes()).hexdigest(),
        "splits": {name: {"rows": len(split), "signal_fraction": float(split[:, 0].mean())} for name, split in splits.items()},
    }
    (args.directory / "higgs_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {output}.", flush=True)


if __name__ == "__main__":
    main()
