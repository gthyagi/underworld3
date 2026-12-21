"""Shared spherical horizons and overlapping geological object labels."""

import numpy as np
from petsc4py import PETSc
from scipy.sparse import coo_matrix


def _mean_values(x, faces):
    """Mean-value coordinates account for irregular angular sampling."""
    i, j, k = np.concatenate([np.roll(faces, r, axis=1) for r in range(3)]).T
    a, b = x[j] - x[i], x[k] - x[i]
    u, v = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    area = np.linalg.norm(np.cross(a, b), axis=1)
    if np.any(area == 0):
        raise ValueError("Degenerate horizon triangle")
    tangent = area / (u * v + (a * b).sum(axis=1))
    return coo_matrix(
        (np.r_[tangent / u, tangent / v], (np.r_[i, i], np.r_[j, k])),
        shape=(len(x), len(x)),
    ).tocsr()


def reconstruct_horizons(
    points, triangles, tetrahedra, *, fixed, max_shift, iterations=5
):
    """Smooth connected spherical horizons while protecting incident tetrahedra.

    Parameters
    ----------
    points : array (N, 3)
        Cartesian positions relative to the sphere centre.
    triangles : array (F, 3)
        Horizon vertex indices. Join both sides using common vertex IDs.
    tetrahedra : array (M, 4)
        Complete incident stars in positive VTK orientation. Use replicated
        input on all participating ranks before partitioning.
    fixed : boolean array (N,)
        Pin exterior points, open rims and intentional discontinuities.
    max_shift : float
        Maximum radial displacement in the units of points.
    iterations : int
        Number of half-relaxed mean-value averaging steps.

    Returns
    -------
    numpy.ndarray
        New coordinates with unchanged connectivity and angular positions.
        Backtracking protects weak cells and the 0.01 scaled Jacobian cutoff.
    """
    from underworld3.utilities.tetrahedral_smoothing import _signed_quality

    x = np.asarray(points, float)
    faces, cells = np.asarray(triangles), np.asarray(tetrahedra)
    fixed = np.asarray(fixed, bool)
    if fixed.shape != (len(x),) or not np.isfinite(max_shift) or max_shift < 0:
        raise ValueError(
            "Expected one constraint per point and a finite nonnegative shift"
        )
    for ids in (faces, cells):
        if ids.min() < 0 or ids.max() >= len(x):
            raise ValueError("Invalid vertex index")
    weights = _mean_values(x, faces)
    total = np.asarray(weights.sum(axis=1)).ravel()
    moving = (total > 0) & ~fixed
    radius = np.linalg.norm(x, axis=1)
    if np.any(radius[moving] <= max_shift):
        raise ValueError("Radial motion must stay away from the origin")
    target = radius.copy()
    for _ in range(iterations):
        mean = (weights @ target)[moving] / total[moving]
        target[moving] = (target[moving] + mean) / 2
    shift = np.clip(target - radius, -max_shift, max_shift)
    result = x.copy()
    stars = cells[moving[cells].any(axis=1)]
    if not len(stars):
        return result

    def quality(rows):
        return np.concatenate(
            [
                _signed_quality(result[stars[b]])
                for b in np.array_split(rows, 1 + len(rows) // 50000)
            ]
        )

    affected = np.arange(len(stars))
    initial = quality(affected)
    if not np.all(initial > 0):
        raise ValueError("Expected positive incident tetrahedra")
    floor = np.maximum(0.9 * initial, np.minimum(initial, 0.01))
    # Recheck every star touched by a rollback, including adjacent horizons.
    for step in range(16):
        result[moving] = x[moving] * (1 + shift[moving, None] / radius[moving, None])
        failed = affected[quality(affected) < floor[affected]]
        if not len(failed):
            return result
        vertices = np.unique(stars[failed])
        shift[vertices] *= 0.5 if step < 10 else 0
        changed = np.zeros(len(x), bool)
        changed[vertices] = True
        affected = np.flatnonzero(changed[stars].any(axis=1))
    raise RuntimeError("Unable to protect incident cells")


def label_geological_objects(dm, *, polylines=None, surfaces=None, volumes=None):
    """Attach overlapping dimension-specific labels to an interpolated 3D plex.

    Parameters
    ----------
    dm : PETSc.DMPlex
        Mesh before UW3 construction.
    polylines, surfaces, volumes : dict, optional
        Map unique names to local edge pairs, triangle triples or cell indices.
        Indices start at zero within the local vertex or cell stratum.
        Supply identical names on all ranks, including empty local objects.

    Returns
    -------
    dict
        Local counts by name. Labels use value 1 without closure.
    """
    if dm.getDimension() != 3 or dm.getDepth() != 3:
        raise ValueError("Expected an interpolated three-dimensional plex")
    start, end = dm.getDepthStratum(0)
    groups = {}
    for depth, objects in enumerate((polylines, surfaces, volumes), 1):
        lo, hi = dm.getDepthStratum(depth)
        for name, indices in (objects or {}).items():
            if name in groups or dm.hasLabel(name):
                raise ValueError(f"Duplicate geological label {name}")
            ids = np.asarray(indices)
            if ids.size and ids.dtype.kind not in "iu":
                raise ValueError("Expected integer indices")
            if not ids.size:
                points = []
            elif depth == 3:
                if ids.ndim != 1 or np.any((ids < 0) | (ids >= hi - lo)):
                    raise ValueError(f"Invalid cells for {name}")
                points = ids + lo
            else:
                if ids.shape != (len(ids), depth + 1) or np.any(
                    (ids < 0) | (ids >= end - start)
                ):
                    raise ValueError(f"Invalid connectivity for {name}")
                points = []
                for row in np.asarray(ids + start, dtype=PETSc.IntType):
                    entity = dm.getFullJoin(row)
                    if len(entity) != 1 or not lo <= entity[0] < hi:
                        raise ValueError(f"Missing entity in {name}")
                    points.append(int(entity[0]))
            groups[name] = np.unique(np.asarray(points, dtype=PETSc.IntType))
    for name, points in groups.items():
        dm.createLabel(name)
        index = PETSc.IS().createGeneral(points, comm=PETSc.COMM_SELF)
        dm.getLabel(name).setStratumIS(1, index)
        index.destroy()
    return {name: len(points) for name, points in groups.items()}
