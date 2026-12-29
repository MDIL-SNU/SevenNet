"""Optional CUDA neighbor builder for large periodic ASE systems."""

import itertools
import math

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _component(pos, frac, cell, i, j, axis: tl.constexpr):
        d = tl.load(pos + 3 * j + axis) - tl.load(pos + 3 * i + axis)
        for a in tl.static_range(3):
            shift = tl.load(frac + 3 * i + a) - tl.load(frac + 3 * j + a)
            d += tl.floor(shift + 0.5) * tl.load(cell + 3 * a + axis)
        return d

    @triton.jit
    def _search(
        pos,
        frac,
        cell,
        bins,
        adjacent,
        start,
        order,
        neighbors,
        counts,
        radius2,
        slots,
        block: tl.constexpr,
        capacity: tl.constexpr,
    ):
        # One program per atom, searching its bin and 26 adjacent bins.
        i = tl.program_id(0)
        lane = tl.arange(0, block)
        b = tl.load(bins + i)
        active = lane < 27 * slots
        other = tl.load(adjacent + b * 27 + lane // slots, mask=active, other=0)
        p = tl.load(start + other) + lane % slots
        valid = active & (p < tl.load(start + other + 1))
        j = tl.load(order + p, mask=valid, other=0)
        d2 = tl.full((block,), 0.0, tl.float64)
        for axis in tl.static_range(3):
            d = _component(pos, frac, cell, i, j, axis)
            d2 += d * d
        keep = valid & (j != i) & (d2 < tl.load(radius2))
        idx = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(neighbors + i * capacity + idx, j, mask=keep & (idx < capacity))
        # Count all matches so the caller can reject overflow before packing.
        tl.store(counts + i, tl.sum(keep.to(tl.int32), 0))

    @triton.jit
    def _pack(
        neighbors, ends, pos, frac, cell, index, vectors, m, capacity: tl.constexpr
    ):
        i = tl.program_id(0)
        lane = tl.arange(0, capacity)
        offset = tl.load(ends + i - 1, mask=i > 0, other=0) + lane
        valid = offset < tl.load(ends + i)
        j = tl.load(neighbors + i * capacity + lane, mask=valid, other=0)
        tl.store(index + offset, i, mask=valid)
        tl.store(index + m + offset, j, mask=valid)
        for axis in tl.static_range(3):
            d = _component(pos, frac, cell, i, j, axis)
            tl.store(vectors + 3 * offset + axis, d, mask=valid)


def triton_neighbor_list(atoms, cutoff, device):
    """Return CUDA edges for SevenNetCalculator or None for its usual builder.

    Each cell height must span at least three cutoffs. This ensures distinct
    adjacent bins and a unique periodic image per pair within the cutoff.
    """
    if (
        triton is None
        or device.type != 'cuda'
        or not atoms.pbc.all()
        or not len(atoms)
    ):
        return None
    capacity = 256
    n = len(atoms)
    if not atoms.cell.volume or n * capacity >= 2**31:
        return None
    inv = np.linalg.inv(atoms.cell.array)
    shape = np.floor(1 / (np.linalg.norm(inv, axis=0) * cutoff)).astype(int)
    num_bins = math.prod(shape.tolist())
    if min(shape) < 3 or num_bins > max(512, n):
        return None

    with torch.cuda.device(device):
        pos = torch.as_tensor(
            atoms.positions, device=device, dtype=torch.float64
        ).contiguous()
        cell = torch.as_tensor(atoms.cell.array, device=device).contiguous()
        frac = (pos @ torch.as_tensor(inv, device=device)).contiguous()
        grid = torch.as_tensor(shape, device=device)
        stride = torch.tensor([shape[1] * shape[2], shape[2], 1], device=device)
        coords = (frac.remainder(1) * grid).long().minimum(grid - 1)
        bins = (coords * stride).sum(1).int()
        keys, order = bins.sort()
        ids = torch.arange(num_bins + 1, device=device, dtype=torch.int32)
        start = torch.searchsorted(keys, ids, out_int32=True)
        slots = int(start.diff().max())
        if slots > capacity:
            return None
        xyz = ids[:-1, None] // stride % grid
        delta = torch.tensor(
            list(itertools.product((-1, 0, 1), repeat=3)), device=device
        )
        adjacent = (((xyz[:, None] + delta) % grid) * stride).sum(2).int()
        neighbors = torch.empty((n, capacity), device=device, dtype=torch.int32)
        counts = torch.empty(n, device=device, dtype=torch.int32)
        radius2 = pos.new_tensor(cutoff**2)
        _search[(n,)](
            pos,
            frac,
            cell,
            bins,
            adjacent,
            start,
            order.int(),
            neighbors,
            counts,
            radius2,
            slots,
            triton.next_power_of_2(27 * slots),
            capacity,
        )
        if int(counts.max()) > capacity:
            return None
        ends = counts.cumsum(0)
        m = int(ends[-1])
        index = torch.empty((2, m), device=device, dtype=torch.long)
        vectors = torch.empty((m, 3), device=device, dtype=torch.float32)
        if m:
            _pack[(n,)](
                neighbors, ends, pos, frac, cell, index, vectors, m, capacity
            )
        return index, vectors
