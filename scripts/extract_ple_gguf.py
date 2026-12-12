#!/usr/bin/env python3
"""Extract per_layer_token_embd.weight from a combined Qwen4 GGUF into a standalone PLE GGUF shard.

Set STRATA_CONTROL=/path/to/strata-control (or pass --strata-control) so Strata's bundled gguf library is found.
"""
import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to combined Qwen4 GGUF file")
    ap.add_argument("--out", required=True, help="Output path for standalone PLE GGUF shard")
    ap.add_argument(
        "--strata-control",
        default=os.environ.get("STRATA_CONTROL", os.path.expanduser("~/.local/opt/strata-control")),
        help="Path to strata-control directory containing tools/_paths.py",
    )
    a = ap.parse_args()

    sys.path.insert(0, str(Path(a.strata_control) / "tools"))
    from _paths import gguf_lib

    gguf = gguf_lib()

    r = gguf.GGUFReader(str(a.gguf))
    ple = [t for t in r.tensors if t.name == "per_layer_token_embd.weight"]
    if not ple:
        sys.exit("per_layer_token_embd.weight not found in " + a.gguf)
    t = ple[0]
    print(f"Found {t.name}: shape={tuple(t.shape)} type={t.tensor_type.name} nbytes={t.n_bytes}", flush=True)

    w = gguf.GGUFWriter(a.out, arch="qwen4exp")
    w.data_alignment = r.alignment
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        # Only copy essential general/qwen4exp metadata (skip huge tokenizer arrays)
        if key.startswith("tokenizer."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        val = f.contents()
        if vtype == gguf.GGUFValueType.ARRAY:
            sub = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
            w.add_array(key, val) if sub is None else w.add_key_value(key, val, vtype, sub_type=sub)
        else:
            w.add_key_value(key, val, vtype)

    w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"Wrote standalone PLE shard: {a.out} ({Path(a.out).stat().st_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
