#!/usr/bin/env python3
"""Attach a llama.cpp GGUF imatrix of Qwen4-35B-A3B to a Qwen4Converter recipe CSV.

The GGUF imatrix (for example Unsloth's `imatrix_unsloth.gguf`) holds, per routed bank
`blk.N.ffn_{gate,up,down}_exps.weight`, the sums of squared inputs `in_sum2` ([256, columns],
expert-major) and the tokens each expert saw, `counts` ([256]). Each expert's importance is
`in_sum2 / counts`; an expert no token reached gets ones. The converter's CSV uses logical names,
so `blk.N.ffn_gate_exps.weight` becomes `layers.N.mlp.experts.gate_proj`, and the values go in
the CSV's third column as base64 FP32. Only the projections named by `--projections` get one.

Requires NumPy.
"""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

EXPERTS = 256
LAYERS = 40
COLUMNS = {"gate": 2048, "up": 2048, "down": 512}
LOGICAL = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
GGUF_F32 = 0


def read_gguf_tensors(path):
    """Returns {name: float32 array} for the F32 tensors of a GGUF file, and its metadata."""
    data = path.read_bytes()
    offset = 0

    def read(fmt):
        nonlocal offset
        values = struct.unpack_from("<" + fmt, data, offset)
        offset += struct.calcsize("<" + fmt)
        return values[0]

    def string():
        nonlocal offset
        size = read("Q")
        value = data[offset:offset + size].decode("utf-8")
        offset += size
        return value

    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q",
               12: "d"}

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            element, count = read("I"), read("Q")
            return [value(element) for _ in range(count)]
        return read(scalars[kind])

    if data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    offset = 4
    version, tensor_count, metadata_count = read("I"), read("Q"), read("Q")
    if version < 2:
        raise ValueError(f"unsupported GGUF version {version}")
    metadata = {}
    for _ in range(metadata_count):
        key = string()
        metadata[key] = value(read("I"))
    infos = []
    for _ in range(tensor_count):
        name = string()
        dims = [read("Q") for _ in range(read("I"))]
        kind, start = read("I"), read("Q")
        infos.append((name, dims, kind, start))
    alignment = metadata.get("general.alignment", 32)
    base = (offset + alignment - 1) // alignment * alignment
    tensors = {}
    for name, dims, kind, start in infos:
        if kind != GGUF_F32:
            raise ValueError(f"{name}: expected F32, found type {kind}")
        count = int(np.prod(dims))
        tensors[name] = np.frombuffer(data, dtype="<f4", count=count, offset=base + start)
    return tensors, metadata, hashlib.sha256(data).hexdigest()


def prepare(source, recipe, output, projections):
    with recipe.open(newline="") as file:
        rows = list(csv.DictReader(file))
    by_name = {row["name"]: row for row in rows}
    if len(by_name) != len(rows):
        raise ValueError("duplicate recipe keys")
    tensors, metadata, digest = read_gguf_tensors(source)
    payloads, report = {}, {}
    for layer in range(LAYERS):
        means = {}
        for kind in COLUMNS:
            gguf = f"blk.{layer}.ffn_{kind}_exps.weight"
            sums = tensors[gguf + ".in_sum2"].reshape(EXPERTS, COLUMNS[kind])
            counts = tensors[gguf + ".counts"].reshape(EXPERTS)
            if not np.isfinite(sums).all() or (sums < 0).any() or (counts < 0).any():
                raise ValueError(f"{gguf}: invalid statistics")
            unseen = np.flatnonzero(counts == 0)
            mean = sums / np.maximum(counts, 1)[:, None]
            mean[unseen, :] = 1
            means[kind] = mean
            observed = mean[counts > 0]
            ratio = observed.max(axis=1) / np.maximum(np.median(observed, axis=1), 1e-30)
            report[gguf] = dict(
                unobserved=unseen.tolist(), tokens_min=float(counts[counts > 0].min()),
                tokens_median=float(np.median(counts)), tokens_max=float(counts.max()),
                max_over_median=[float(ratio.min()), float(np.median(ratio)), float(ratio.max())])
        if not np.array_equal(means["gate"], means["up"]):
            # Gate and up read the same input, so their statistics should match.
            raise ValueError(f"layer {layer}: gate and up statistics differ")
        for kind in projections:
            name = f"layers.{layer}.mlp.experts.{LOGICAL[kind]}"
            row = by_name.get(name)
            if row is None or row["format"] in ("F16", "F32"):
                raise ValueError(f"{name}: missing from the recipe or unquantized")
            payloads[name] = base64.b64encode(
                means[kind].astype("<f4").tobytes()).decode("ascii")
    with output.open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["name", "format", "imatrix"])
        for row in rows:
            writer.writerow([row["name"], row["format"], payloads.get(row["name"], "")])
    summary = dict(
        source=str(source.resolve()), sha256=digest, recipe=str(recipe.resolve()),
        output=str(output.resolve()), projections=projections, written=len(payloads),
        datasets=metadata.get("imatrix.datasets"), chunk_count=metadata.get("imatrix.chunk_count"),
        chunk_size=metadata.get("imatrix.chunk_size"),
        unobserved={name: entry["unobserved"] for name, entry in report.items()
                    if entry["unobserved"]})
    with output.with_suffix(output.suffix + ".json").open("x") as file:
        json.dump(dict(summary, statistics=report), file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--imatrix", type=Path, required=True, help="GGUF imatrix")
    parser.add_argument("--recipe", type=Path, required=True, help="name,format recipe CSV")
    parser.add_argument("--output", type=Path, required=True, help="name,format,imatrix CSV")
    parser.add_argument("--projections", default="gate,up",
                        help="comma-separated routed projections to attach: gate, up, down")
    args = parser.parse_args()
    projections = args.projections.split(",")
    if not projections or any(kind not in COLUMNS for kind in projections):
        parser.error("--projections takes gate, up and down")
    prepare(args.imatrix, args.recipe, args.output, projections)


if __name__ == "__main__":
    main()
