"""Write a copy of a merged 65-expert checkpoint in which the last expert of some blocks is inert.

This is how "the 16-block model with the security expert of block i masked" becomes a checkpoint that
vLLM can load: a byte copy of the trained checkpoint in which, for block i, the last router row is
replaced by an inert row (see secmoe.routed_expert.inert_router_rows) and the last expert's weights by
zeros. Such an expert is in no token's top k and takes no share of the softmax, so the block computes
what the original block computes. Nothing is loaded into memory and no tensor library is needed:
the file is copied and three byte ranges per block are overwritten.

    masked_checkpoint("outputs/routed16_lr1.6e-4/merged", "outputs/h3_rank/inert_rows.safetensors",
                      blocks=[7], out_dir="outputs/h3_tmp/merged")

safetensors layout: 8 bytes (header length, little endian), the JSON header with dtype, shape and
data_offsets per tensor, then the data; offsets count from the end of the header.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Iterable

ELEMENT_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}
WEIGHTS = "model.safetensors"


def read_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """The tensor table of a safetensors file (without its metadata entry) and the offset where the data starts."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def write_safetensors(path: str | Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
    """Write name -> (dtype, shape, raw bytes) as a safetensors file. For small files: rows, test fixtures."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset, blobs = 0, []
    for name, (dtype, shape, data) in sorted(tensors.items()):
        count = ELEMENT_BYTES[dtype]
        for dim in shape:
            count *= dim
        if len(data) != count:
            raise ValueError(f"{name}: {len(data)} bytes for dtype {dtype} and shape {shape}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)  # the format wants the data aligned to 8 bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for data in blobs:
            f.write(data)


def read_tensor_bytes(path: str | Path, name: str) -> tuple[bytes, str, list[int]]:
    """The raw bytes, dtype and shape of one tensor."""
    header, start = read_header(path)
    if name not in header:
        raise KeyError(f"{path}: no tensor {name!r}")
    entry = header[name]
    begin, end = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(start + begin)
        return f.read(end - begin), entry["dtype"], list(entry["shape"])


def block_patches(header: dict[str, Any], start: int, block: int, row: bytes, row_dtype: str) -> list[tuple[int, bytes]]:
    """(file offset, bytes) for the three ranges that make the last expert of `block` inert."""
    prefix = f"model.layers.{block}.mlp."
    names = {"gate": prefix + "gate.weight", "gate_up": prefix + "experts.gate_up_proj", "down": prefix + "experts.down_proj"}
    for name in names.values():
        if name not in header:
            raise KeyError(f"the checkpoint has no tensor {name!r}")
    patches = []
    for key, name in names.items():
        entry = header[name]
        size = ELEMENT_BYTES.get(entry["dtype"])
        if size is None:
            raise ValueError(f"{name}: unsupported dtype {entry['dtype']}")
        shape = entry["shape"]
        per_expert = size
        for dim in shape[1:]:
            per_expert *= dim
        begin, end = entry["data_offsets"]
        if end - begin != shape[0] * per_expert:
            raise ValueError(f"{name}: {end - begin} bytes do not match shape {shape}")
        offset = start + begin + (shape[0] - 1) * per_expert  # the last expert's slice
        if key == "gate":
            if row_dtype != entry["dtype"] or len(row) != per_expert:
                raise ValueError(f"the inert row for block {block} is {row_dtype} with {len(row)} bytes, "
                                 f"the router row is {entry['dtype']} with {per_expert} bytes")
            patches.append((offset, row))
        else:
            patches.append((offset, bytes(per_expert)))  # zeros: an all-zero pattern is 0.0 in every float format
    return patches


def masked_checkpoint(merged_dir: str | Path, rows_path: str | Path, blocks: Iterable[int], out_dir: str | Path,
                      row_set: str = "single") -> dict[str, Any]:
    """Copy `merged_dir` to `out_dir` with the last expert of each of `blocks` made inert.

    `rows_path` holds the inert router rows as `<row_set>.layers.<i>.router_row`, in the checkpoint's
    dtype. "single" rows were computed with only that block masked, "all" rows with every block
    masked; use the set that matches what is being built. Every patched range is read back and
    compared. Returns what was done.
    """
    merged_dir, out_dir = Path(merged_dir), Path(out_dir)
    blocks = sorted({int(b) for b in blocks})
    source = merged_dir / WEIGHTS
    header, start = read_header(source)
    patches: list[tuple[int, bytes]] = []
    for block in blocks:
        row, dtype, _shape = read_tensor_bytes(rows_path, f"{row_set}.layers.{block}.router_row")
        patches += block_patches(header, start, block, row, dtype)

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in merged_dir.iterdir():  # config, tokenizer, chat template
        if item.is_file() and item.name != WEIGHTS:
            shutil.copyfile(item, out_dir / item.name)
    target, tmp = out_dir / WEIGHTS, out_dir / (WEIGHTS + ".tmp")
    shutil.copyfile(source, tmp)
    with open(tmp, "r+b") as f:
        for offset, data in patches:
            f.seek(offset)
            f.write(data)
        f.flush()
        os.fsync(f.fileno())
    with open(tmp, "rb") as f:  # read back what was written
        for offset, data in patches:
            f.seek(offset)
            if f.read(len(data)) != data:
                raise OSError(f"{tmp}: the bytes at offset {offset} are not the ones written")
    if os.path.getsize(tmp) != os.path.getsize(source) or read_header(tmp) != (header, start):
        raise OSError(f"{tmp}: size or header differs from {source}")
    os.replace(tmp, target)
    return {"source": str(source), "out": str(target), "blocks": blocks, "row_set": row_set, "ranges": len(patches),
            "bytes_patched": sum(len(d) for _, d in patches), "file_bytes": os.path.getsize(target),
            "seconds": time.time() - t0}
