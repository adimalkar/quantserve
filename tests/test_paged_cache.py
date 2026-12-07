"""Unit tests for Paged KV Cache simulator and memory fragmentation."""
import pytest
from src.internals.paged_cache_sim import PagedKVCacheSimulator


def test_paged_cache_allocation_and_fragmentation():
    # 256MB memory pool, block size = 16 tokens
    sim = PagedKVCacheSimulator(total_memory_mb=256.0, block_size_tokens=16, bytes_per_token=1024)

    # Allocate sequence with 20 tokens -> needs ceil(20 / 16) = 2 blocks = 32 slots
    ok = sim.allocate_sequence("seq_01", prompt_len=20)
    assert ok is True

    stats = sim.get_fragmentation_stats()
    assert stats.active_sequences == 1
    assert stats.active_tokens == 20
    assert stats.allocated_slots == 32
    # 12 wasted slots out of 32 = 37.5% internal fragmentation
    assert pytest.approx(stats.internal_fragmentation_pct, abs=0.1) == 37.5

    # Append tokens until 32
    for _ in range(12):
        sim.append_token("seq_01")

    stats = sim.get_fragmentation_stats()
    assert stats.active_tokens == 32
    assert stats.allocated_slots == 32
    assert stats.internal_fragmentation_pct == 0.0

    # Appending token 33 triggers allocation of 3rd block (16 more slots = 48 slots)
    sim.append_token("seq_01")
    stats = sim.get_fragmentation_stats()
    assert stats.active_tokens == 33
    assert stats.allocated_slots == 48

    # Free sequence returns all blocks
    sim.free_sequence("seq_01")
    stats = sim.get_fragmentation_stats()
    assert stats.active_sequences == 0
    assert stats.active_tokens == 0
    assert stats.allocated_slots == 0


def test_paged_cache_zero_prompt_append_allocates_block():
    sim = PagedKVCacheSimulator(total_memory_mb=1.0, block_size_tokens=16, bytes_per_token=1024)
    initial_free = len(sim.free_blocks)

    assert sim.allocate_sequence("seq_zero", prompt_len=0) is True
    stats = sim.get_fragmentation_stats()
    assert stats.active_sequences == 1
    assert stats.active_tokens == 0
    assert stats.allocated_slots == 0
    assert len(sim.free_blocks) == initial_free

    # First decoded token must allocate the first physical block
    assert sim.append_token("seq_zero") is True
    stats = sim.get_fragmentation_stats()
    assert stats.active_tokens == 1
    assert stats.allocated_slots == 16
    assert stats.internal_fragmentation_pct == pytest.approx(93.75)
    assert len(sim.free_blocks) == initial_free - 1

    # Fill remaining 15 slots in the first block, then spill into a second block
    for _ in range(15):
        assert sim.append_token("seq_zero") is True
    stats = sim.get_fragmentation_stats()
    assert stats.active_tokens == 16
    assert stats.allocated_slots == 16
    assert stats.internal_fragmentation_pct == 0.0

    assert sim.append_token("seq_zero") is True
    stats = sim.get_fragmentation_stats()
    assert stats.active_tokens == 17
    assert stats.allocated_slots == 32
    assert stats.internal_fragmentation_pct > 0.0
    assert len(sim.free_blocks) == initial_free - 2

    # With zero blocks available, appending token 1 to a zero-prompt sequence fails cleanly
    empty_sim = PagedKVCacheSimulator(total_memory_mb=0.0, block_size_tokens=16, bytes_per_token=1024)
    assert empty_sim.allocate_sequence("seq_oom", prompt_len=0) is True
    assert empty_sim.append_token("seq_oom") is False
    assert empty_sim.get_fragmentation_stats().active_tokens == 0


def test_paged_cache_duplicate_sequence_and_reallocation():
    sim = PagedKVCacheSimulator(total_memory_mb=1.0, block_size_tokens=16, bytes_per_token=1024)
    initial_free = len(sim.free_blocks)

    assert sim.allocate_sequence("seq_dup", prompt_len=16) is True
    assert len(sim.free_blocks) == initial_free - 1

    with pytest.raises(ValueError, match="already allocated"):
        sim.allocate_sequence("seq_dup", prompt_len=16)

    # Rejecting duplicate allocation must not leak blocks
    assert len(sim.free_blocks) == initial_free - 1

    sim.free_sequence("seq_dup")
    assert len(sim.free_blocks) == initial_free
    assert sim.allocate_sequence("seq_dup", prompt_len=32) is True
    assert len(sim.free_blocks) == initial_free - 2


def test_paged_cache_input_validation():
    with pytest.raises(ValueError):
        PagedKVCacheSimulator(total_memory_mb=-1.0)
    with pytest.raises(ValueError):
        PagedKVCacheSimulator(total_memory_mb=float("nan"))
    with pytest.raises(ValueError):
        PagedKVCacheSimulator(block_size_tokens=0)
    with pytest.raises(ValueError):
        PagedKVCacheSimulator(bytes_per_token=0)

    sim = PagedKVCacheSimulator(total_memory_mb=1.0, block_size_tokens=16, bytes_per_token=1024)
    with pytest.raises(ValueError):
        sim.allocate_sequence("seq_neg", prompt_len=-1)
    assert sim.append_token("missing_seq") is False

