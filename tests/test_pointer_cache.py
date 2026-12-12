"""Pointer-table cache lifetime and mutation checks; installed package, CPU only."""

import weakref

import pytest
import torch

from megamok.warp_specialized import _table_ptrs


def test_new_table_with_recycled_identity_decodes_new_payload():
    payloads = [torch.empty(1), torch.empty(1)]
    seen = {}
    for _ in range(10000):
        table = torch.empty(8, dtype=torch.uint8)
        key = id(table), table.data_ptr()
        old = seen.get(key)
        first = payloads[1] if old and old[1] == payloads[0].data_ptr() else payloads[0]
        table.view(torch.int64).fill_(first.data_ptr())
        assert _table_ptrs(table, 1, first) == [first.data_ptr()]
        if old is not None and old[0]() is None:
            return  # A different table reused both the object ID and storage address.
        seen[key] = weakref.ref(table), first.data_ptr()
        del table
    pytest.skip("CPU allocator did not recycle a table's ID and address")


def test_mutating_later_entries_invalidates_cached_decode():
    first, second, replacement = [torch.empty(1) for _ in range(3)]
    table = torch.tensor([first.data_ptr(), second.data_ptr()], dtype=torch.int64).view(torch.uint8)
    assert _table_ptrs(table, 2, first) == [first.data_ptr(), second.data_ptr()]
    table.view(torch.int64)[1] = replacement.data_ptr()
    assert _table_ptrs(table, 2, first) == [first.data_ptr(), replacement.data_ptr()]


def test_cached_table_still_validates_representative_pointer():
    first, other = torch.empty(1), torch.empty(1)
    table = torch.tensor([first.data_ptr()], dtype=torch.int64).view(torch.uint8)
    assert _table_ptrs(table, 1, first) == [first.data_ptr()]
    with pytest.raises(RuntimeError, match="representative tensor"):
        _table_ptrs(table, 1, other)


def test_inference_table_without_version_counter_can_change():
    first, second, replacement = [torch.empty(1) for _ in range(3)]
    with torch.inference_mode():
        table = torch.tensor([first.data_ptr(), second.data_ptr()], dtype=torch.int64).view(torch.uint8)
        assert _table_ptrs(table, 2, first) == [first.data_ptr(), second.data_ptr()]
        table.view(torch.int64)[1] = replacement.data_ptr()
        assert _table_ptrs(table, 2, first) == [first.data_ptr(), replacement.data_ptr()]
