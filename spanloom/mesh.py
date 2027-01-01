"""Map visible sections of ATLAS-30K polylines into native scan coordinates."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    suffix = ".dll" if sys.platform.startswith("win") else ".so"
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("_span" + suffix)))
    ip, vp = ct.c_int, ct.c_void_p
    lib.span_abi.argtypes = []
    lib.span_abi.restype = ip
    if lib.span_abi() != 1:
        raise RuntimeError("Rebuild the Spanloom kernel")
    lib.span_grid.argtypes = [ip, ip, ip, ip, vp, vp]
    lib.span_grid.restype = vp
    lib.span_free.argtypes = [vp]
    lib.span_free.restype = None
    lib.span_query.argtypes = [vp, ip, vp, vp, ip]
    lib.span_query.restype = ip
    return lib


def _grid(a, dtype, dim):
    a = np.require(a, dtype=dtype, requirements=["C", "ALIGNED"])
    if a.ndim != dim or not np.isfinite(a).all():
        raise ValueError("Expected a finite array of the specified dimension")
    return a


def _faces(f, cols):
    """Face numbers are twice the row-major cell index plus the triangle bit."""
    a = f // 2 + (f // 2) // (cols - 1)
    hi = f & 1
    return np.column_stack((a + hi, a + cols, a + 1 + cols * hi))


def _length(v):
    return np.sqrt(np.einsum("ij,ij->i", v, v))


class Chart:
    """One chart, used serially. UV uses floating pixel coordinates, X right, Y down."""

    handle = None

    def __init__(self, xy, xyz, flags, canvas):
        self.xy = _grid(xy, np.float64, 3)
        self.xyz = _grid(xyz, np.float64, 3)
        flags = np.asarray(flags)
        self.rows, self.cols, k = self.xy.shape
        n, m = self.rows, self.cols
        if k != 2 or self.xyz.shape != (n, m, 3) or flags.shape != (n - 1, m - 1):
            raise ValueError("Grid / mask shape mismatch")
        if (
            flags.dtype.kind not in "iu"
            or flags.max(initial=0) > 3
            or flags.min(initial=0) < 0
        ):
            raise ValueError("Use only ATLAS triangle bits 1 and 2")
        self.flags = _grid(flags, np.uint8, 2)
        w, h = canvas
        if not (
            1 <= w <= 16384
            and 1 <= h <= 16384
            and int(w) == w
            and int(h) == h
            and 2 <= m <= 4096
            and 2 <= n <= 4096
        ):
            raise ValueError("Invalid canvas or mesh size")
        self.size = (int(w), int(h))
        if np.abs(self.xy).max() > 32768 or np.abs(self.xyz).max() > 1e7:
            raise ValueError("Implausible coordinates")
        bad = self.xyz.min(axis=-1) < 0
        if bad.any():
            common = bad[1:, :-1] | bad[:-1, 1:]
            if (
                (common & (self.flags != 0))
                | (bad[:-1, :-1] & ((self.flags & 1) != 0))
                | (bad[1:, 1:] & ((self.flags & 2) != 0))
            ).any():
                raise ValueError("Triangle references a missing vertex")
        self.lib = _kernel()
        self.handle = self.lib.span_grid(
            n, m, int(w), int(h), self.xy.ctypes.data, self.flags.ctypes.data
        )
        if not self.handle:
            raise RuntimeError("Could not index this chart")

    def close(self):
        if self.handle:
            self.lib.span_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def intervals(self, rays):
        """Return [source row, face, start fraction, end fraction]; -1 void, -2 overlap."""
        r = _grid(rays, np.float64, 2)
        if not self.handle or r.shape[1] != 4 or len(r) > 1_000_000:
            raise ValueError("Expected an open chart and N×4 rays")
        if not len(r):
            return np.empty((0, 4))
        if np.abs(r).max() > 1e6:
            raise ValueError("Ray outside supported coordinate range")
        a = np.empty((3 * len(r), 4))
        for _ in range(2):
            t = self.lib.span_query(
                self.handle, len(r), r.ctypes.data, a.ctypes.data, len(a)
            )
            if t < 1:
                raise RuntimeError("Invalid interval query or resource limit reached")
            if t <= len(a):
                return a[:t]
            a = np.empty((t, 4))
        raise RuntimeError("Output count changed")

    def project(self, faces, uv):
        """Lift known face/UV pairs; no search or extrapolation."""
        raw = np.asarray(faces)
        if raw.size and raw.dtype.kind not in "iu":
            raise ValueError("Use integer face IDs")
        f = np.asarray(raw, dtype=np.int64)
        uv = np.asarray(uv, dtype=np.float64)
        if f.ndim != 1 or uv.shape != (len(f), 2) or not np.isfinite(uv).all():
            raise ValueError("Expected finite points and matching faces")
        if (
            np.any(f < 0)
            or np.any(f >= 2 * self.flags.size)
            or np.any((self.flags.ravel()[f // 2] & (1 << (f & 1))) == 0)
        ):
            raise ValueError("The face does not exist")
        vertices = _faces(f, self.cols)
        a, b, c = self.xy.reshape(-1, 2)[vertices].transpose(1, 0, 2)
        x, y = (b - a).T
        s, t = (c - a).T
        du, dv = (uv - a).T
        det = x * t - y * s
        if np.any(np.abs(det) < 1e-10):
            raise ValueError("Degenerate face")
        v = (du * t - dv * s) / det
        w = (dv * x - du * y) / det
        bary = np.column_stack((1 - v - w, v, w))
        if np.any(bary < -1e-7):
            raise ValueError("Point outside indicated face")
        return np.einsum("ni,nij->nj", bary, self.xyz.reshape(-1, 3)[vertices])

    def cut(self, rays):
        """Return all nonempty fragments, their endpoints and jump guard."""
        rays = np.asarray(rays, dtype=np.float64)
        table = self.intervals(rays)
        pos = np.flatnonzero(table[:, 1] >= 0)
        row, f = table[pos, :2].astype(np.int64).T
        lr = table[pos, 2:]
        start = rays[row, :2]
        d = rays[row, 2:] - start
        p = self.project(f, start + lr[:, 0, None] * d)
        q = self.project(f, start + lr[:, 1, None] * d)
        # Require a common mesh vertex as well as XYZ continuity. Two
        # unconnected charts can meet within the floating-point tolerance.
        v = _faces(f, self.cols)
        shared = (v[:-1, :, None] == v[1:, None, :]).any(axis=(1, 2))
        join = np.zeros(len(f), bool)
        join[1:] = (np.diff(pos) == 1) & shared & (_length(q[:-1] - p[1:]) < 1e-6)
        return row, f, lr, p, q, join, table

    def physical_widths(self, rays):
        """Length on the mesh along UV crossbars. A cut bar has no measured width."""
        a, f, lr, p, q, join, _ = self.cut(rays)
        ok = np.ones(len(rays), bool)
        bad = (lr[:, 0] > 0) & ~join
        ok[a[bad]] = False
        arc = np.bincount(a, _length(q - p), minlength=len(rays)).astype(
            np.float64, copy=False
        )
        coverage = np.bincount(a, lr[:, 1] - lr[:, 0], minlength=len(rays))
        ok &= np.abs(coverage - 1) <= 1e-10
        ok &= arc > 0
        arc[~ok] = np.nan
        return arc
