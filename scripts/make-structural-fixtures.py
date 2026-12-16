#!/usr/bin/env python3
"""Generate deterministic structural GGUF fixtures (stdlib only).

The fixtures under `crates/forge-core/tests/fixtures/gguf/structural/` cover
the payload-lazy GGUF inspection contract: valid v2/v3 headers, metadata,
tensor geometry, empty tensors, truncation boundaries and malformed inputs.
The generator is dependency-free and writes exact bytes independent of the
host machine.

Usage:
    python3 scripts/make-structural-fixtures.py          # write fixtures
    python3 scripts/make-structural-fixtures.py --check  # verify committed bytes
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# GGUF metadata value types.
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = range(10)
UINT64, INT64, FLOAT64 = 10, 11, 12

# GGML tensor dtypes used by fixtures.
F32 = 0
Q4_0 = 2
Q4_1 = 3
BF16 = 30


def p_string(value: bytes | str) -> bytes:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def p_value(vtype: int, value: object) -> bytes:
    if vtype == UINT8:
        return struct.pack("<B", value)
    if vtype == INT8:
        return struct.pack("<b", value)
    if vtype == UINT16:
        return struct.pack("<H", value)
    if vtype == INT16:
        return struct.pack("<h", value)
    if vtype == UINT32:
        return struct.pack("<I", value)
    if vtype == INT32:
        return struct.pack("<i", value)
    if vtype == FLOAT32:
        return struct.pack("<f", value)
    if vtype == BOOL:
        return struct.pack("<?", bool(value))
    if vtype == STRING:
        return p_string(value)
    if vtype == UINT64:
        return struct.pack("<Q", value)
    if vtype == INT64:
        return struct.pack("<q", value)
    if vtype == FLOAT64:
        return struct.pack("<d", value)
    raise ValueError(f"unsupported scalar metadata type {vtype}")


def kv(key: bytes | str, vtype: int, value: object) -> bytes:
    return p_string(key) + struct.pack("<I", vtype) + p_value(vtype, value)


def kv_array(key: bytes | str, elem_type: int, values: list[object]) -> bytes:
    body = b"".join(p_value(elem_type, value) for value in values)
    return (
        p_string(key)
        + struct.pack("<I", ARRAY)
        + struct.pack("<IQ", elem_type, len(values))
        + body
    )


def kv_raw(key: bytes | str, vtype: int, raw_payload: bytes) -> bytes:
    return p_string(key) + struct.pack("<I", vtype) + raw_payload


def tensor_info(
    name: bytes | str,
    dimensions: list[int],
    dtype: int,
    offset: int = 0,
) -> bytes:
    raw = p_string(name) + struct.pack("<I", len(dimensions))
    raw += b"".join(struct.pack("<Q", dim) for dim in dimensions)
    raw += struct.pack("<IQ", dtype, offset)
    return raw


def align_up(value: int, alignment: int) -> int:
    remainder = value % alignment
    return value if remainder == 0 else value + alignment - remainder


def build_gguf(
    *,
    version: int = 3,
    metadata: bytes = b"",
    metadata_count: int = 0,
    tensors: list[bytes] | None = None,
    tensor_count: int | None = None,
    alignment: int = DEFAULT_ALIGNMENT,
    payload: bytes | None = None,
    truncate_to: int | None = None,
) -> bytes:
    tensors = tensors or []
    if tensor_count is None:
        tensor_count = len(tensors)
    head = MAGIC + struct.pack("<IQQ", version, tensor_count, metadata_count)
    body = metadata + b"".join(tensors)
    raw = head + body
    if tensors:
        data_start = align_up(len(raw), alignment)
        raw += b"\0" * (data_start - len(raw))
        if payload is not None:
            raw += payload
    else:
        raw += payload or b""
    if truncate_to is not None:
        raw = raw[:truncate_to]
    return raw


def base_metadata(arch: str = "llama") -> bytes:
    return kv("general.architecture", STRING, arch) + kv(
        "general.alignment", UINT32, DEFAULT_ALIGNMENT
    )


def build_fixtures() -> dict[str, bytes]:
    fixtures: dict[str, bytes] = {}

    # Valid v2 with metadata types and two tensors (F32 + Q4_0).
    f32_payload = struct.pack("<4f", 1.0, -2.0, 0.5, 4.0)
    q4_payload = bytes([0x00, 0x3C] + list(range(16)))
    payload_v2 = f32_payload + b"\0" * (32 - len(f32_payload)) + q4_payload
    payload_v2 += b"\0" * (align_up(len(q4_payload), 32) - len(q4_payload))
    fixtures["valid-v2.gguf"] = build_gguf(
        version=2,
        metadata=base_metadata()
        + kv("test.label", STRING, "structural-fixture")
        + kv_array("test.values", UINT16, [7, 9]),
        metadata_count=4,
        tensors=[
            tensor_info("a.weight", [4], F32, 0),
            tensor_info("b.weight", [32], Q4_0, 32),
        ],
        payload=payload_v2,
    )

    # Valid v3 with one F32 tensor (payload padded to the alignment).
    payload_v3 = struct.pack("<4f", 0.25, 0.5, 0.75, 1.0) + b"\0" * 16
    fixtures["valid-v3.gguf"] = build_gguf(
        version=3,
        metadata=base_metadata(),
        metadata_count=2,
        tensors=[tensor_info("test.weight", [4], F32, 0)],
        payload=payload_v3,
    )

    # Valid boundary: zero-element tensor followed by a normal F32 tensor.
    fixtures["valid-zero-tensor.gguf"] = build_gguf(
        version=3,
        metadata=base_metadata(),
        metadata_count=2,
        tensors=[
            tensor_info("empty.weight", [0], F32, 0),
            tensor_info("test.weight", [4], F32, 0),
        ],
        payload=payload_v3,
    )

    # Valid boundary: no tensors (data_start is unaligned tensor-info end).
    fixtures["valid-empty-tensors.gguf"] = build_gguf(
        version=3,
        metadata=base_metadata(),
        metadata_count=2,
        tensors=[],
    )

    # Valid boundary: accepted decimal/bool/float/array metadata.
    fixtures["valid-metadata-matrix.gguf"] = build_gguf(
        version=3,
        metadata=base_metadata()
        + kv("test.u8", UINT8, 200)
        + kv("test.i8", INT8, -5)
        + kv("test.u16", UINT16, 65000)
        + kv("test.i16", INT16, -300)
        + kv("test.u32", UINT32, 4000000000)
        + kv("test.i32", INT32, -2000000000)
        + kv("test.f32", FLOAT32, 1.5)
        + kv("test.u64", UINT64, 1 << 40)
        + kv("test.i64", INT64, -(1 << 40))
        + kv("test.f64", FLOAT64, -2.25)
        + kv("test.bool", BOOL, True)
        + kv_array("test.f32_array", FLOAT32, [0.5, -0.5]),
        metadata_count=14,
    )

    fixtures["invalid-magic.gguf"] = b"XGUF" + struct.pack("<IQQ", 3, 0, 0)
    fixtures["invalid-version-1.gguf"] = build_gguf(version=1)
    fixtures["invalid-version-4.gguf"] = build_gguf(version=4)
    fixtures["truncated-header.gguf"] = build_gguf(truncate_to=12)
    fixtures["truncated-metadata.gguf"] = build_gguf(
        metadata=p_string("general.architecture") + struct.pack("<I", STRING),
        metadata_count=3,
    )
    fixtures["truncated-tensor-info.gguf"] = (
        MAGIC
        + struct.pack("<IQQ", 3, 1, 2)
        + base_metadata()
        + b"\x04\x00"
    )
    fixtures["truncated-payload.gguf"] = build_gguf(
        tensors=[tensor_info("test.weight", [4], F32, 0)],
        payload=b"\0" * 16,
    )
    fixtures["invalid-offset-gap.gguf"] = build_gguf(
        tensors=[
            tensor_info("first.weight", [4], F32, 0),
            tensor_info("second.weight", [4], F32, 16),
        ],
        payload=b"\0" * 64,
    )
    fixtures["invalid-tensor-rank.gguf"] = build_gguf(
        tensors=[tensor_info("rank5.weight", [1, 1, 1, 1, 1], F32, 0)],
        payload=b"\0" * 32,
    )
    fixtures["invalid-tensor-name-length.gguf"] = build_gguf(
        tensors=[tensor_info("x" * 64, [4], F32, 0)],
        payload=b"\0" * 32,
    )
    fixtures["unsupported-dtype-id.gguf"] = build_gguf(
        tensors=[tensor_info("test.weight", [4], 4, 0)],
        payload=b"\0" * 32,
    )
    fixtures["unsupported-quant-geometry.gguf"] = build_gguf(
        tensors=[tensor_info("test.weight", [32], Q4_1, 0)],
        payload=b"\0" * 32,
    )
    fixtures["invalid-block-divisibility.gguf"] = build_gguf(
        tensors=[tensor_info("test.weight", [16], Q4_0, 0)],
        payload=b"\0" * 32,
    )
    fixtures["invalid-quant-rank-zero.gguf"] = build_gguf(
        tensors=[tensor_info("test.weight", [], Q4_0, 0)],
        payload=b"\0" * 32,
    )
    fixtures["invalid-dimension-overflow.gguf"] = build_gguf(
        tensors=[tensor_info("too.big", [1 << 40, 1 << 40], F32, 0)],
        payload=b"\0" * 32,
    )
    fixtures["invalid-dimension-native-level.gguf"] = build_gguf(
        tensors=[tensor_info("too.big", [(1 << 63) + 1], F32, 0)],
        payload=b"\0" * 32,
    )
    fixtures["malformed-bool.gguf"] = build_gguf(
        metadata=kv_raw("test.bool", BOOL, b"\x02"),
        metadata_count=1,
    )
    fixtures["malformed-nested-array.gguf"] = build_gguf(
        metadata=p_string("test.nested")
        + struct.pack("<IIQ", ARRAY, ARRAY, 0),
        metadata_count=1,
    )
    fixtures["duplicate-metadata-key.gguf"] = build_gguf(
        metadata=kv("test.dup", UINT32, 1) + kv("test.dup", UINT32, 2),
        metadata_count=2,
    )
    fixtures["bad-alignment.gguf"] = build_gguf(
        metadata=kv("general.alignment", UINT32, 24),
        metadata_count=1,
        alignment=24,
    )
    fixtures["malformed-alignment-type.gguf"] = build_gguf(
        metadata=kv("general.alignment", UINT64, 32),
        metadata_count=1,
    )
    fixtures["non-utf8-string.gguf"] = build_gguf(
        metadata=kv_raw("general.architecture", STRING, p_string(b"\xff")),
        metadata_count=1,
    )
    fixtures["non-ascii-metadata-key.gguf"] = build_gguf(
        metadata=kv("général", STRING, "x"),
        metadata_count=1,
    )

    return fixtures


def target_dir() -> Path:
    return (
        Path(__file__).resolve().parent.parent
        / "crates"
        / "forge-core"
        / "tests"
        / "fixtures"
        / "gguf"
        / "structural"
    )


def main() -> int:
    check = sys.argv[1:] == ["--check"]
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit(__doc__)
    out_dir = target_dir()
    fixtures = build_fixtures()
    if check:
        actual = {p.name for p in out_dir.glob("*.gguf")}
        expected = set(fixtures)
        problems = []
        if actual != expected:
            problems.append(
                f"fixture set differs: missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
            )
        for name, payload in fixtures.items():
            path = out_dir / name
            if path.is_file() and path.read_bytes() != payload:
                problems.append(f"content mismatch: {name}")
        if problems:
            for problem in problems:
                print(f"ERROR: {problem}", file=sys.stderr)
            return 1
        print(f"structural fixtures verified: {len(fixtures)} files match generator bytes")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("*.gguf"):
        if existing.name not in fixtures:
            existing.unlink()
    for name, payload in fixtures.items():
        (out_dir / name).write_bytes(payload)
    print(f"wrote {len(fixtures)} structural fixtures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
