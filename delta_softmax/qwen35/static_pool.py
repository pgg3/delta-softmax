from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import torch



@dataclass
class PoolStepStats:
    evicted_by_measure: int
    evicted_by_watermark: int
    active_blocks: int
    active_tokens: int


class SharedPhysicalBlockPool:
    """Cross-layer pre-allocated physical block pool for Qwen3.5 full-attention layers.

    Supports BF16/FP16 or FP8 KV storage with zero runtime buffer growth, measure-threshold
    punching, global watermark direct page reclaim, and unified .dmem snapshot persistence.
    """

    def __init__(
        self,
        capacity: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        erase_dim: int,
        kv_dtype: str = "bf16",
        compute_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        unlimited: bool = False,
        grow_step_blocks: int = 4096,
        eviction_policy: str = "measure",
    ) -> None:
        if min(capacity, num_kv_heads, block_size, head_dim, erase_dim) <= 0:
            raise ValueError("SharedPhysicalBlockPool dimensions must be positive")
        if eviction_policy not in ("measure", "sliding_window", "full_kv"):
            raise ValueError(f"Unsupported eviction_policy={eviction_policy!r}")
        self.capacity = int(capacity)
        self._initial_capacity = int(capacity)
        self.unlimited = bool(unlimited)
        self.grow_step_blocks = max(64, int(grow_step_blocks))
        self.eviction_policy = str(eviction_policy)
        self.num_kv_heads = int(num_kv_heads)
        self.block_size = int(block_size)
        self.head_dim = int(head_dim)
        self.erase_dim = int(erase_dim)
        self.kv_dtype = kv_dtype
        self.compute_dtype = compute_dtype
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None and torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())

        if kv_dtype == "fp8":
            storage_dtype = torch.float8_e4m3fn
            self.k_scales = torch.ones((capacity, num_kv_heads, block_size, 1), dtype=torch.float32, device=self.device)
            self.v_scales = torch.ones((capacity, num_kv_heads, block_size, 1), dtype=torch.float32, device=self.device)
        else:
            if kv_dtype == "fp32":
                storage_dtype = torch.float32
            elif kv_dtype == "fp16":
                storage_dtype = torch.float16
            else:
                storage_dtype = torch.bfloat16
            self.k_scales = None
            self.v_scales = None

        self.storage_dtype = storage_dtype
        self.k_blocks = torch.zeros((capacity, num_kv_heads, block_size, head_dim), dtype=storage_dtype, device=self.device)
        self.v_blocks = torch.zeros((capacity, num_kv_heads, block_size, head_dim), dtype=storage_dtype, device=self.device)
        self.w_blocks = torch.zeros((capacity, num_kv_heads, erase_dim), dtype=torch.float32, device=self.device)
        self.gamma_blocks = torch.zeros((capacity, num_kv_heads), dtype=torch.float32, device=self.device)
        self.log_mass_blocks = torch.zeros((capacity, num_kv_heads), dtype=torch.float32, device=self.device)

        self.ref_counts: list[int] = [0] * capacity
        self._free_stack: list[int] = list(range(capacity - 1, -1, -1))
        self._layers: list[StaticLayerPoolView] = []

    def register_layer(self, view: StaticLayerPoolView) -> None:
        self._layers.append(view)

    def grow_capacity(self, min_extra_blocks: int) -> int:
        add_blk = max(self.grow_step_blocks, int(min_extra_blocks))
        if add_blk <= 0:
            return self.capacity
        old_cap = self.capacity
        new_cap = old_cap + add_blk
        self.k_blocks = torch.cat(
            [
                self.k_blocks,
                torch.zeros(
                    (add_blk, self.num_kv_heads, self.block_size, self.head_dim),
                    dtype=self.storage_dtype,
                    device=self.device,
                ),
            ],
            dim=0,
        )
        self.v_blocks = torch.cat(
            [
                self.v_blocks,
                torch.zeros(
                    (add_blk, self.num_kv_heads, self.block_size, self.head_dim),
                    dtype=self.storage_dtype,
                    device=self.device,
                ),
            ],
            dim=0,
        )
        self.w_blocks = torch.cat(
            [
                self.w_blocks,
                torch.zeros((add_blk, self.num_kv_heads, self.erase_dim), dtype=torch.float32, device=self.device),
            ],
            dim=0,
        )
        self.gamma_blocks = torch.cat(
            [
                self.gamma_blocks,
                torch.zeros((add_blk, self.num_kv_heads), dtype=torch.float32, device=self.device),
            ],
            dim=0,
        )
        self.log_mass_blocks = torch.cat(
            [
                self.log_mass_blocks,
                torch.zeros((add_blk, self.num_kv_heads), dtype=torch.float32, device=self.device),
            ],
            dim=0,
        )
        if self.k_scales is not None and self.v_scales is not None:
            self.k_scales = torch.cat(
                [
                    self.k_scales,
                    torch.ones(
                        (add_blk, self.num_kv_heads, self.block_size, 1), dtype=torch.float32, device=self.device
                    ),
                ],
                dim=0,
            )
            self.v_scales = torch.cat(
                [
                    self.v_scales,
                    torch.ones(
                        (add_blk, self.num_kv_heads, self.block_size, 1), dtype=torch.float32, device=self.device
                    ),
                ],
                dim=0,
            )
        self.ref_counts.extend([0] * add_blk)
        self._free_stack = list(range(new_cap - 1, old_cap - 1, -1)) + self._free_stack
        self.capacity = new_cap
        return new_cap

    def reset(self) -> None:
        if self.unlimited and self.capacity > self._initial_capacity:
            init_c = self._initial_capacity
            self.k_blocks = self.k_blocks[:init_c].clone()
            self.v_blocks = self.v_blocks[:init_c].clone()
            self.w_blocks = self.w_blocks[:init_c].clone()
            self.gamma_blocks = self.gamma_blocks[:init_c].clone()
            self.log_mass_blocks = self.log_mass_blocks[:init_c].clone()
            if self.k_scales is not None and self.v_scales is not None:
                self.k_scales = self.k_scales[:init_c].clone()
                self.v_scales = self.v_scales[:init_c].clone()
            self.capacity = init_c
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self.ref_counts = [0] * self.capacity
        self._free_stack = list(range(self.capacity - 1, -1, -1))

    @property
    def num_free(self) -> int:
        return len(self._free_stack)

    @property
    def num_allocated(self) -> int:
        return self.capacity - len(self._free_stack)

    def allocated_bytes(self) -> int:
        total = (
            self.k_blocks.numel() * self.k_blocks.element_size()
            + self.v_blocks.numel() * self.v_blocks.element_size()
            + self.w_blocks.numel() * self.w_blocks.element_size()
            + self.gamma_blocks.numel() * self.gamma_blocks.element_size()
            + self.log_mass_blocks.numel() * self.log_mass_blocks.element_size()
        )
        if self.k_scales is not None and self.v_scales is not None:
            total += self.k_scales.numel() * 4 + self.v_scales.numel() * 4
        return total

    def write_kv_slots(self, slot_t: torch.Tensor, k_blk: torch.Tensor, v_blk: torch.Tensor) -> None:
        if self.kv_dtype == "fp8":
            fmax = float(torch.finfo(torch.float8_e4m3fn).max)
            kf = k_blk.float()
            vf = v_blk.float()
            ks = kf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / fmax
            vs = vf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / fmax
            k_fp8 = (kf / ks).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
            v_fp8 = (vf / vs).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
            self.k_blocks.view(torch.uint8).index_copy_(0, slot_t, k_fp8.view(torch.uint8))
            self.v_blocks.view(torch.uint8).index_copy_(0, slot_t, v_fp8.view(torch.uint8))
            assert self.k_scales is not None and self.v_scales is not None
            self.k_scales.index_copy_(0, slot_t, ks)
            self.v_scales.index_copy_(0, slot_t, vs)
        else:
            self.k_blocks.index_copy_(0, slot_t, k_blk.to(self.storage_dtype))
            self.v_blocks.index_copy_(0, slot_t, v_blk.to(self.storage_dtype))

    def read_kv_slots(self, slot_t: torch.Tensor, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if slot_t.numel() == 0:
            empty = torch.empty((0, self.num_kv_heads, self.block_size, self.head_dim), dtype=out_dtype, device=self.device)
            return empty, empty.clone()
        # MPS index_select corrupts int64 index views with non-zero storage_offset when n_pages > tile_size.
        if slot_t.device.type == "mps" and slot_t.storage_offset() != 0:
            slot_t = slot_t.clone()
        if self.kv_dtype == "fp8":
            kb = self.k_blocks.view(torch.uint8).index_select(0, slot_t).view(torch.float8_e4m3fn)
            vb = self.v_blocks.view(torch.uint8).index_select(0, slot_t).view(torch.float8_e4m3fn)
            assert self.k_scales is not None and self.v_scales is not None
            ks = self.k_scales.index_select(0, slot_t).to(out_dtype)
            vs = self.v_scales.index_select(0, slot_t).to(out_dtype)
            return kb.to(out_dtype) * ks, vb.to(out_dtype) * vs
        kb = self.k_blocks.index_select(0, slot_t)
        vb = self.v_blocks.index_select(0, slot_t)
        return kb.to(out_dtype), vb.to(out_dtype)

    def alloc_many(self, count: int) -> list[int]:
        if count <= 0:
            return []
        if count > len(self._free_stack):
            raise MemoryError(f"SharedPhysicalBlockPool out of blocks: need={count}, free={len(self._free_stack)}")
        out = [self._free_stack.pop() for _ in range(count)]
        for bid in out:
            self.ref_counts[bid] = 1
        return out

    def release_many(self, block_ids: list[int]) -> None:
        for bid in block_ids:
            if not (0 <= bid < self.capacity) or self.ref_counts[bid] <= 0:
                raise ValueError(f"Invalid release on physical block {bid}")
            self.ref_counts[bid] -= 1
            if self.ref_counts[bid] == 0:
                self._free_stack.append(bid)

    def reclaim_global_watermark(self, needed: int) -> int:
        if needed <= 0 or not self._layers:
            return 0
        fair_share = max(1, self.capacity // len(self._layers))
        dev = self.device

        def _collect_gpu(
            only_over_quota: bool, keep_recent: bool, keep_sink: bool = True
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
            slot_slices: list[torch.Tensor] = []
            orig_slices: list[torch.Tensor] = []
            pos_slices: list[torch.Tensor] = []
            exc_slices: list[torch.Tensor] = []
            lyr_slices: list[torch.Tensor] = []
            for l_idx, lp in enumerate(self._layers):
                n_cur = len(lp.active_slots)
                if n_cur == 0 or (only_over_quota and n_cur <= fair_share):
                    continue
                prot_sink = min(lp.sink_blocks, n_cur) if keep_sink else 0
                prot_recent = min(lp.recent_blocks, max(0, n_cur - prot_sink)) if keep_recent else 0
                end_idx = n_cur - prot_recent
                if end_idx <= prot_sink:
                    continue
                cnt = end_idx - prot_sink
                slot_t_all = lp.active_slot_tensor()
                orig_t_all = lp.active_orig_tensor()
                slot_slices.append(slot_t_all[prot_sink:end_idx])
                orig_slices.append(orig_t_all[prot_sink:end_idx])
                pos_slices.append(torch.arange(prot_sink, end_idx, device=dev, dtype=torch.int64))
                excess = max(0, n_cur - fair_share)
                exc_slices.append(torch.full((cnt,), excess, device=dev, dtype=torch.int64))
                lyr_slices.append(torch.full((cnt,), l_idx, device=dev, dtype=torch.int64))

            if not slot_slices:
                return None
            cand_slots = torch.cat(slot_slices, dim=0) if len(slot_slices) > 1 else slot_slices[0]
            cand_orig = torch.cat(orig_slices, dim=0) if len(orig_slices) > 1 else orig_slices[0]
            cand_pos = torch.cat(pos_slices, dim=0) if len(pos_slices) > 1 else pos_slices[0]
            cand_exc = torch.cat(exc_slices, dim=0) if len(exc_slices) > 1 else exc_slices[0]
            cand_lyr = torch.cat(lyr_slices, dim=0) if len(lyr_slices) > 1 else lyr_slices[0]

            if self.eviction_policy == "sliding_window":
                # Pure StreamingLLM (Sink + FIFO Sliding Window): ignore log_mass & gamma,
                # evict strictly oldest non-sink pages balanced across layers via (-excess, orig_page, l_idx, pos).
                key_hi = torch.zeros_like(cand_orig)
            else:
                scores = self.log_mass_blocks.index_select(0, cand_slots).amax(dim=-1)
                gammas = self.gamma_blocks.index_select(0, cand_slots).mean(dim=-1)

                # Pack exact 7-tuple lexicographic order into two positive int64 keys:
                # (tier, round(lm, 4), -round(gamma, 5), -excess, orig_page, l_idx, pos)
                tier = (scores >= -1e-4).to(torch.int64)
                lm_q = torch.round(scores.clamp(-1e5, 1e5) * 10000.0).to(torch.int64) + (1 << 30)
                ng_q = (-torch.round(gammas.clamp(-50.0, 50.0) * 100000.0).to(torch.int64)) + (1 << 23)
                key_hi = (tier << 55) | (lm_q << 24) | (ng_q & 0xFFFFFF)

            neg_exc = ((1 << 18) - 1) - cand_exc.clamp(0, (1 << 18) - 1)
            orig_c = cand_orig.clamp(0, (1 << 21) - 1)
            lyr_c = cand_lyr & 0xFF
            pos_c = cand_pos.clamp(0, 0xFFFF)
            key_lo = (neg_exc << 45) | (orig_c << 24) | (lyr_c << 16) | pos_c
            return key_hi, key_lo, cand_lyr, cand_pos

        packed = _collect_gpu(only_over_quota=True, keep_recent=True)
        if packed is None or packed[0].numel() < needed:
            packed = _collect_gpu(only_over_quota=False, keep_recent=True)
        if packed is None or packed[0].numel() < needed:
            packed = _collect_gpu(only_over_quota=False, keep_recent=False)
        if packed is None or packed[0].numel() < needed:
            packed = _collect_gpu(only_over_quota=False, keep_recent=False, keep_sink=False)
        if packed is None or packed[0].numel() == 0:
            return 0

        key_hi, key_lo, cand_lyr, cand_pos = packed
        n_cand = int(key_hi.numel())
        take = min(int(needed), n_cand)
        if take == 1:
            min_hi = key_hi.amin()
            masked_lo = torch.where(key_hi == min_hi, key_lo, torch.iinfo(torch.int64).max)
            best_idx = int(masked_lo.argmin().item())
            l_idx = int(cand_lyr[best_idx].item())
            pos = int(cand_pos[best_idx].item())
            return self._layers[l_idx].drop_positions({pos})

        ord_lo = torch.argsort(key_lo, stable=True)
        ord_hi = torch.argsort(key_hi.index_select(0, ord_lo), stable=True)
        chosen_idx = ord_lo.index_select(0, ord_hi[:take])
        chosen_lyrs: list[int] = cand_lyr.index_select(0, chosen_idx).tolist()
        chosen_poss: list[int] = cand_pos.index_select(0, chosen_idx).tolist()
        drops_by_layer: dict[int, set[int]] = {}
        for l_idx, pos in zip(chosen_lyrs, chosen_poss):
            drops_by_layer.setdefault(int(l_idx), set()).add(int(pos))
        reclaimed = 0
        for l_idx, drop_set in drops_by_layer.items():
            reclaimed += self._layers[l_idx].drop_positions(drop_set)
        return reclaimed


class StaticLayerPoolView:
    """Per-full-attention-layer logical page table backed by SharedPhysicalBlockPool."""

    def __init__(
        self,
        shared_pool: SharedPhysicalBlockPool,
        layer_idx: int,
        evict_eps: float = 0.01,
        sink_blocks: int = 4,
        recent_blocks: int = 16,
    ) -> None:
        self.pool = shared_pool
        self.layer_idx = int(layer_idx)
        self.block_size = shared_pool.block_size
        self.num_kv_heads = shared_pool.num_kv_heads
        self.head_dim = shared_pool.head_dim
        self.erase_dim = shared_pool.erase_dim
        self.evict_eps = float(evict_eps)
        self.log_evict_eps = math.log(self.evict_eps)
        self.sink_blocks = int(sink_blocks)
        self.recent_blocks = int(recent_blocks)
        self.device = shared_pool.device

        self.tail_k = torch.zeros((self.num_kv_heads, self.block_size, self.head_dim), dtype=shared_pool.compute_dtype, device=self.device)
        self.tail_v = torch.zeros((self.num_kv_heads, self.block_size, self.head_dim), dtype=shared_pool.compute_dtype, device=self.device)
        self.tail_w_raw = torch.zeros((self.num_kv_heads, self.block_size, self.erase_dim), dtype=torch.float32, device=self.device)
        self.tail_gamma = torch.zeros((self.num_kv_heads, self.block_size), dtype=torch.float32, device=self.device)
        self.tail_len: int = 0

        self.active_slots: list[int] = []
        self.active_orig_pages: list[int] = []
        init_buf_cap = max(64, int(shared_pool.capacity))
        self._slot_buf = torch.empty((init_buf_cap,), dtype=torch.long, device=self.device)
        self._orig_buf = torch.empty((init_buf_cap,), dtype=torch.long, device=self.device)
        self._buf_dirty: bool = False
        self._cached_slot_t: torch.Tensor | None = None
        self.total_closed_pages: int = 0
        self.total_seen_tokens: int = 0
        self.total_evicted_by_measure: int = 0
        self.total_evicted_by_watermark: int = 0

        self.pool.register_layer(self)

    def _ensure_index_bufs(self) -> None:
        n = len(self.active_slots)
        if n == 0:
            self._buf_dirty = False
            return
        same_dev = self._slot_buf.device.type == self.device.type and (
            self.device.index is None or self._slot_buf.device.index == self.device.index
        )
        if not same_dev or self._slot_buf.numel() < n:
            prev_cap = self._slot_buf.numel() if same_dev and self._slot_buf.numel() < n else 0
            new_cap = max(n + 256, prev_cap * 2, int(self.pool.capacity))
            self._slot_buf = torch.empty((new_cap,), dtype=torch.long, device=self.device)
            self._orig_buf = torch.empty((new_cap,), dtype=torch.long, device=self.device)
            self._buf_dirty = True
        if self._buf_dirty:
            self._slot_buf[:n].copy_(torch.tensor(self.active_slots, dtype=torch.long))
            self._orig_buf[:n].copy_(torch.tensor(self.active_orig_pages, dtype=torch.long))
            self._buf_dirty = False

    def _append_index_buf_entries(self, new_slots: list[int], new_origs: list[int], prev_len: int) -> None:
        need_cap = prev_len + len(new_slots)
        same_dev = self._slot_buf.device.type == self.device.type and (
            self.device.index is None or self._slot_buf.device.index == self.device.index
        )
        if not same_dev or self._slot_buf.numel() < need_cap or self._buf_dirty:
            self._buf_dirty = True
            self._ensure_index_bufs()
            return
        if len(new_slots) == 1:
            self._slot_buf[prev_len] = int(new_slots[0])
            self._orig_buf[prev_len] = int(new_origs[0])
        else:
            self._slot_buf[prev_len:need_cap].copy_(torch.tensor(new_slots, dtype=torch.long))
            self._orig_buf[prev_len:need_cap].copy_(torch.tensor(new_origs, dtype=torch.long))

    def reset(self) -> None:
        if self.active_slots:
            self.pool.release_many(list(self.active_slots))
        self.active_slots.clear()
        self.active_orig_pages.clear()
        self._buf_dirty = False
        self._cached_slot_t = None
        self.tail_len = 0
        self.total_closed_pages = 0
        self.total_seen_tokens = 0
        self.total_evicted_by_measure = 0
        self.total_evicted_by_watermark = 0

    @property
    def num_active_blocks(self) -> int:
        return len(self.active_slots)

    @property
    def num_active_tokens(self) -> int:
        return len(self.active_slots) * self.block_size + self.tail_len

    def active_slot_tensor(self) -> torch.Tensor:
        n = len(self.active_slots)
        if n == 0:
            return self._slot_buf[:0]
        self._ensure_index_bufs()
        return self._slot_buf[:n]

    def active_orig_tensor(self) -> torch.Tensor:
        n = len(self.active_orig_pages)
        if n == 0:
            return self._orig_buf[:0]
        self._ensure_index_bufs()
        return self._orig_buf[:n]

    def drop_positions(self, drop_indices: set[int]) -> int:
        if not drop_indices:
            return 0
        n_prev = len(self.active_slots)
        # Fast GPU compaction when dropping a single position while index buffers are clean
        can_fast_compact = (
            not self._buf_dirty
            and self._slot_buf.device == self.device
            and self._slot_buf.numel() >= n_prev
            and len(drop_indices) == 1
        )
        if can_fast_compact:
            d_pos = next(iter(drop_indices))
            if 0 <= d_pos < n_prev:
                freed_slot = self.active_slots.pop(d_pos)
                self.active_orig_pages.pop(d_pos)
                if d_pos < n_prev - 1:
                    self._slot_buf[d_pos : n_prev - 1].copy_(self._slot_buf[d_pos + 1 : n_prev].clone())
                    self._orig_buf[d_pos : n_prev - 1].copy_(self._orig_buf[d_pos + 1 : n_prev].clone())
                self._cached_slot_t = None
                self.pool.release_many([freed_slot])
                self.total_evicted_by_watermark += 1
                return 1

        to_free: list[int] = []
        next_slots: list[int] = []
        next_pages: list[int] = []
        for idx, (slot, orig_p) in enumerate(zip(self.active_slots, self.active_orig_pages)):
            if idx in drop_indices:
                to_free.append(slot)
            else:
                next_slots.append(slot)
                next_pages.append(orig_p)
        self.active_slots = next_slots
        self.active_orig_pages = next_pages
        self._buf_dirty = True
        self._cached_slot_t = None
        self.pool.release_many(to_free)
        self.total_evicted_by_watermark += len(to_free)
        return len(to_free)

    def punch_dead_blocks_already_updated(self, slot_t: torch.Tensor | None = None) -> int:
        """Punches blocks whose `pool.log_mass_blocks` was already updated in-place on device."""
        n_act = len(self.active_slots)
        prot_sink = min(self.sink_blocks, n_act)
        if n_act <= prot_sink:
            return 0
        if slot_t is None:
            slot_t = self.active_slot_tensor()
        updated = self.pool.log_mass_blocks.index_select(0, slot_t)
        max_head_log = updated.amax(dim=-1)
        if not bool((max_head_log[prot_sink:] < self.log_evict_eps).any().item()):
            return 0
        dead_flags = (max_head_log < self.log_evict_eps).tolist()
        to_free: list[int] = []
        next_slots: list[int] = []
        next_pages: list[int] = []
        for idx, (slot, orig_p, is_dead) in enumerate(zip(self.active_slots, self.active_orig_pages, dead_flags)):
            if idx >= prot_sink and is_dead:
                to_free.append(slot)
            else:
                next_slots.append(slot)
                next_pages.append(orig_p)
        if to_free:
            self.active_slots = next_slots
            self.active_orig_pages = next_pages
            self._buf_dirty = True
            self._cached_slot_t = None
            self.pool.release_many(to_free)
            self.total_evicted_by_measure += len(to_free)
        return len(to_free)

    def apply_damage_and_punch(
        self,
        total_damage: torch.Tensor,
        slot_t: torch.Tensor | None = None,
        prev_log_mass: torch.Tensor | None = None,
        *,
        sync_evict: bool = True,
    ) -> int:
        """Subtracts damage [num_kv_heads, num_active] from active blocks and punches dead blocks."""
        n_act = len(self.active_slots)
        if n_act == 0:
            return 0
        if slot_t is None:
            slot_t = self.active_slot_tensor()
        base_lm = self.pool.log_mass_blocks.index_select(0, slot_t) if prev_log_mass is None else prev_log_mass
        updated = base_lm - total_damage.transpose(0, 1).to(torch.float32)
        self.pool.log_mass_blocks.index_copy_(0, slot_t, updated)
        prot_sink = min(self.sink_blocks, n_act)
        if not sync_evict or n_act <= prot_sink:
            return 0
        max_head_log = updated.amax(dim=-1)
        # Fast GPU-side threshold check: skip full host list transfer & Python loop when no block died.
        if not bool((max_head_log[prot_sink:] < self.log_evict_eps).any().item()):
            return 0
        dead_flags = (max_head_log < self.log_evict_eps).tolist()

        to_free: list[int] = []
        next_slots: list[int] = []
        next_pages: list[int] = []
        for idx, (slot, orig_p, is_dead) in enumerate(zip(self.active_slots, self.active_orig_pages, dead_flags)):
            if idx >= prot_sink and is_dead:
                to_free.append(slot)
            else:
                next_slots.append(slot)
                next_pages.append(orig_p)
        if to_free:
            self.active_slots = next_slots
            self.active_orig_pages = next_pages
            self._buf_dirty = True
            self._cached_slot_t = None
            self.pool.release_many(to_free)
            self.total_evicted_by_measure += len(to_free)
        return len(to_free)

    def commit_closed_single_tail_block(
        self,
        w_page_1: torch.Tensor,
        gamma_page_1: torch.Tensor,
    ) -> tuple[int, int]:
        """Zero-sync fast path when 1-token decode closes `tail_k/tail_v` (init_log_mass == 0)."""
        orig_p = self.total_closed_pages
        self.total_closed_pages += 1
        evicted_w = 0
        if self.pool.num_free < 1:
            if self.pool.unlimited:
                self.pool.grow_capacity(1)
            else:
                evicted_w += self.pool.reclaim_global_watermark(1)
        if self.pool.num_free < 1:
            return 0, evicted_w + 1

        new_slot = self.pool.alloc_many(1)[0]
        prev_len = len(self.active_slots)
        self.active_slots.append(new_slot)
        self.active_orig_pages.append(orig_p)
        self._append_index_buf_entries([new_slot], [orig_p], prev_len)
        self._cached_slot_t = None

        if self.pool.kv_dtype == "fp8":
            slot_1 = self._slot_buf[prev_len : prev_len + 1]
            self.pool.write_kv_slots(slot_1, self.tail_k.unsqueeze(0), self.tail_v.unsqueeze(0))
        else:
            self.pool.k_blocks[new_slot].copy_(self.tail_k.to(self.pool.storage_dtype))
            self.pool.v_blocks[new_slot].copy_(self.tail_v.to(self.pool.storage_dtype))
        self.pool.w_blocks[new_slot].copy_(w_page_1.to(torch.float32))
        self.pool.gamma_blocks[new_slot].copy_(gamma_page_1.to(torch.float32))
        self.pool.log_mass_blocks[new_slot].zero_()
        return 0, evicted_w

    def commit_closed_blocks(
        self,
        k_blk: torch.Tensor,
        v_blk: torch.Tensor,
        w_page: torch.Tensor,
        gamma_page: torch.Tensor,
        init_log_mass: torch.Tensor,
    ) -> tuple[int, int]:
        """Commits closed pages [P_new, H_kv, ...] into shared pool, punching already-dead or watermark pages."""
        p_new = k_blk.size(0)
        if p_new == 0:
            return 0, 0
        max_lm_cpu: list[float] = init_log_mass.amax(dim=-1).tolist()
        evicted_m = 0
        evicted_w = 0

        keep_indices: list[int] = []
        orig_ids: list[int] = []
        for i in range(p_new):
            orig_p = self.total_closed_pages + i
            must_keep_sink = (len(self.active_slots) + len(keep_indices)) < self.sink_blocks
            if must_keep_sink or max_lm_cpu[i] >= self.log_evict_eps:
                keep_indices.append(i)
                orig_ids.append(orig_p)
            else:
                evicted_m += 1

        self.total_closed_pages += p_new
        self.total_evicted_by_measure += evicted_m
        if not keep_indices:
            return evicted_m, 0

        need = len(keep_indices)
        if self.pool.num_free < need:
            if self.pool.unlimited:
                self.pool.grow_capacity(need - self.pool.num_free)
            else:
                deficit = need - self.pool.num_free
                evicted_w += self.pool.reclaim_global_watermark(deficit)

        if self.pool.num_free < need:
            can_take = self.pool.num_free
            evicted_w += need - can_take
            keep_indices = keep_indices[-can_take:] if can_take > 0 else []
            orig_ids = orig_ids[-can_take:] if can_take > 0 else []
            need = len(keep_indices)

        if need == 0:
            return evicted_m, evicted_w

        new_slots = self.pool.alloc_many(need)
        prev_len = len(self.active_slots)
        self.active_slots.extend(new_slots)
        self.active_orig_pages.extend(orig_ids)
        self._append_index_buf_entries(new_slots, orig_ids, prev_len)
        self._cached_slot_t = None

        slot_t = self._slot_buf[prev_len : prev_len + need]
        if need == p_new:
            self.pool.write_kv_slots(slot_t, k_blk, v_blk)
            self.pool.w_blocks.index_copy_(0, slot_t, w_page.to(torch.float32))
            self.pool.gamma_blocks.index_copy_(0, slot_t, gamma_page.to(torch.float32))
            self.pool.log_mass_blocks.index_copy_(0, slot_t, init_log_mass.to(torch.float32))
        else:
            idx_t = torch.tensor(keep_indices, dtype=torch.long).to(self.device)
            self.pool.write_kv_slots(slot_t, k_blk.index_select(0, idx_t), v_blk.index_select(0, idx_t))
            self.pool.w_blocks.index_copy_(0, slot_t, w_page.index_select(0, idx_t).to(torch.float32))
            self.pool.gamma_blocks.index_copy_(0, slot_t, gamma_page.index_select(0, idx_t).to(torch.float32))
            self.pool.log_mass_blocks.index_copy_(0, slot_t, init_log_mass.index_select(0, idx_t).to(torch.float32))
        if self.device.type == "mps":
            torch.mps.synchronize()
        return evicted_m, evicted_w

    def export_layer_snapshot(self) -> dict[str, Any]:
        slot_t = self.active_slot_tensor()
        k_act, v_act = self.pool.read_kv_slots(slot_t, self.pool.compute_dtype)
        return {
            "layer_idx": self.layer_idx,
            "active_orig_pages": list(self.active_orig_pages),
            "total_closed_pages": self.total_closed_pages,
            "total_seen_tokens": self.total_seen_tokens,
            "k_active": k_act.detach().cpu(),
            "v_active": v_act.detach().cpu(),
            "w_active": self.pool.w_blocks.index_select(0, slot_t).detach().cpu(),
            "gamma_active": self.pool.gamma_blocks.index_select(0, slot_t).detach().cpu(),
            "log_mass_active": self.pool.log_mass_blocks.index_select(0, slot_t).detach().cpu(),
            "tail_len": self.tail_len,
            "tail_k": self.tail_k[:, : self.tail_len].detach().cpu(),
            "tail_v": self.tail_v[:, : self.tail_len].detach().cpu(),
            "tail_w_raw": self.tail_w_raw[:, : self.tail_len].detach().cpu(),
            "tail_gamma": self.tail_gamma[:, : self.tail_len].detach().cpu(),
        }

    def restore_layer_snapshot(self, snap: dict[str, Any]) -> None:
        n_act = len(snap["active_orig_pages"])
        if n_act > 0:
            if self.pool.unlimited and self.pool.num_free < n_act:
                self.pool.grow_capacity(n_act - self.pool.num_free)
            slots = self.pool.alloc_many(n_act)
            slot_t = torch.tensor(slots, dtype=torch.long).to(self.device)
            self.pool.write_kv_slots(
                slot_t,
                snap["k_active"].to(self.device),
                snap["v_active"].to(self.device),
            )
            self.pool.w_blocks.index_copy_(0, slot_t, snap["w_active"].to(device=self.device, dtype=torch.float32))
            self.pool.gamma_blocks.index_copy_(0, slot_t, snap["gamma_active"].to(device=self.device, dtype=torch.float32))
            self.pool.log_mass_blocks.index_copy_(0, slot_t, snap["log_mass_active"].to(device=self.device, dtype=torch.float32))
            if self.device.type == "mps":
                torch.mps.synchronize()
            self.active_slots = slots
            self.active_orig_pages = list(snap["active_orig_pages"])
        self._buf_dirty = True
        self._cached_slot_t = None
        self.total_closed_pages = int(snap["total_closed_pages"])
        self.total_seen_tokens = int(snap["total_seen_tokens"])
        t_len = int(snap["tail_len"])
        self.tail_len = t_len
        if t_len > 0:
            self.tail_k[:, :t_len].copy_(snap["tail_k"].to(device=self.device, dtype=self.tail_k.dtype))
            self.tail_v[:, :t_len].copy_(snap["tail_v"].to(device=self.device, dtype=self.tail_v.dtype))
            self.tail_w_raw[:, :t_len].copy_(snap["tail_w_raw"].to(device=self.device, dtype=torch.float32))
            self.tail_gamma[:, :t_len].copy_(snap["tail_gamma"].to(device=self.device, dtype=torch.float32))


def save_hybrid_dmem(
    path: str | Path,
    model_name: str,
    attn_views: list[StaticLayerPoolView],
    gdn_states: dict[int, Any],
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "constant_kv_dmem_v2_qwen35_hybrid",
        "model_name": model_name,
        "attn_layers": [v.export_layer_snapshot() for v in attn_views],
        "gdn_layers": {int(k): st.to_snapshot() for k, st in gdn_states.items()},
    }
    torch.save(payload, str(out_path))
    return out_path


def load_hybrid_dmem(
    path: str | Path,
    shared_pool: SharedPhysicalBlockPool,
    attn_views: list[StaticLayerPoolView],
    gdn_states: dict[int, Any],
) -> dict[str, Any]:
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if payload.get("format") != "constant_kv_dmem_v2_qwen35_hybrid":
        raise ValueError(f"Unsupported .dmem snapshot format: {payload.get('format')!r}")
    for v in attn_views:
        v.reset()
    shared_pool.reset()
    by_layer = {int(s["layer_idx"]): s for s in payload["attn_layers"]}
    for v in attn_views:
        v.restore_layer_snapshot(by_layer[v.layer_idx])
    for l_idx, g_snap in payload["gdn_layers"].items():
        gdn_states[int(l_idx)].load_snapshot_inplace(g_snap)
    return payload
