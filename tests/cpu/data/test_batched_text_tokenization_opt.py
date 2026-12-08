"""CPU unit tests verifying bit-exact equivalence and compact int32 storage for batched text tokenization & packing."""

from __future__ import annotations

import hashlib
import importlib.metadata
import sys
import time
import types

import numpy as np
import pyarrow as pa

if "trl" not in sys.modules:
    try:
        import trl  # noqa: F401
    except ImportError:
        _trl = types.ModuleType("trl")
        _trl_du = types.ModuleType("trl.data_utils")
        _trl_du._pack_bfd = lambda *a, **k: None
        _trl_du._pack_wrapped = lambda *a, **k: None
        sys.modules["trl"] = _trl
        sys.modules["trl.data_utils"] = _trl_du
        _orig_version = importlib.metadata.version
        importlib.metadata.version = lambda name: "0.0.0" if name == "trl" else _orig_version(name)

from halo.data.pipeline.coordinated_map import _compact_packed_table
from halo.data.pipeline.text_rows import build_batched_text_row_processor, build_text_row_processor


class _MockFastTokenizer:
    """Minimal fast-tokenizer stub supporting both single-string and batched-list calls."""

    eos_token_id = 2

    def _encode_one(self, text: str) -> list[int]:
        return [10 + (ord(ch) % 97) for ch in text]

    def __call__(self, text, *, add_special_tokens=False, truncation=False, return_attention_mask=True):
        if isinstance(text, str):
            ids = self._encode_one(text)
            out = {"input_ids": ids}
            if return_attention_mask:
                out["attention_mask"] = [1] * len(ids)
            return out
        ids_batch = [self._encode_one(t) for t in text]
        out = {"input_ids": ids_batch}
        if return_attention_mask:
            out["attention_mask"] = [[1] * len(ids) for ids in ids_batch]
        return out


def _digest_packed_table(table: pa.Table) -> str:
    """Mirror scripts/benchmarks/reference/preparation.py::digest_rows (<i8 normalized)."""
    h = hashlib.sha256()
    for i in range(table.num_rows):
        for col in ("input_ids", "seq_lengths"):
            vals = table[col][i].as_py()
            arr = np.asarray(vals, dtype="<i8")
            h.update(f"{col}|{arr.shape}".encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def test_batched_text_processor_matches_single_row_bit_exact():
    tok = _MockFastTokenizer()
    rows = [
        {"text": "hello world"},
        {"text": ""},
        {"text": None},
        {"text": "a" * 32},
        {"text": "short"},
    ]
    for truncate in (False, True):
        for append_eos in (True, False):
            single_fn = build_text_row_processor(tok, max_length=12, append_eos=append_eos, truncate=truncate)
            batched_fn = build_batched_text_row_processor(
                tok,
                max_length=12,
                append_eos=append_eos,
                truncate=truncate,
                include_attention_mask=True,
            )
            single_out = [single_fn(r) for r in rows]
            batch_in = {"text": [r["text"] for r in rows]}
            batch_out = batched_fn(batch_in)

            assert batch_out["input_ids"] == [r["input_ids"] for r in single_out]
            assert batch_out["attention_mask"] == [r["attention_mask"] for r in single_out]

            packed_fn = build_batched_text_row_processor(
                tok,
                max_length=12,
                append_eos=append_eos,
                truncate=truncate,
                include_attention_mask=False,
                drop_rejected=True,
            )
            packed_out = packed_fn(batch_in)
            assert list(packed_out.keys()) == ["input_ids"]
            assert packed_out["input_ids"] == [r["input_ids"] for r in single_out if r["attention_mask"] != [0]]


def test_compact_packed_table_preserves_int64_digest():
    table_i64 = pa.table(
        {
            "input_ids": pa.array([[10, 20, 30, 2], [40, 50, 2]], type=pa.list_(pa.int64())),
            "seq_lengths": pa.array([[4], [3]], type=pa.list_(pa.int64())),
        }
    )
    table_i32 = _compact_packed_table(table_i64)
    assert table_i32.schema.field("input_ids").type == pa.list_(pa.int32())
    assert table_i32.schema.field("seq_lengths").type == pa.list_(pa.int32())
    assert _digest_packed_table(table_i32) == _digest_packed_table(table_i64)


def test_batched_text_processor_throughput_sanity():
    tok = _MockFastTokenizer()
    texts = [f"sample fineweb document number {i} with tokens" for i in range(2000)]
    t0 = time.perf_counter()
    single_fn = build_text_row_processor(tok, max_length=4096, truncate=False)
    _ = [single_fn({"text": t}) for t in texts]
    t_single = time.perf_counter() - t0

    t1 = time.perf_counter()
    batched_fn = build_batched_text_row_processor(
        tok, max_length=4096, truncate=False, include_attention_mask=False
    )
    _ = batched_fn({"text": texts})
    t_batched = time.perf_counter() - t1
    assert t_batched <= t_single * 1.5
