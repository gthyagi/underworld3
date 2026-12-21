"""Local quality repair for labelled tetrahedral meshes."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from mpi4py import MPI

from underworld3.utilities import place_surface as ps
from underworld3.utilities.reconnect import _TOPOLOGY_LABELS


def _faces(cell):
    return combinations(sorted(cell), 3)


def _edges(cell):
    return combinations(sorted(cell), 2)


def _metrics(p):
    """Unsigned six-volume and the minimum corner scaled Jacobian magnitude."""
    a, b, c = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    volume = abs(np.sum(a * np.cross(b, c), axis=1))
    ab, ac, ad, bc, bd, cd = [np.linalg.norm(e, axis=1) for e in (a, b, c, b - a, c - a, c - b)]
    product = np.maximum.reduce([ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd])
    return volume, np.sqrt(2) * volume / product


def _interior_point(x, shell, opposite):
    """Maximise the distance to the inward half-spaces of a star-shaped cavity."""
    origin = x[shell[0][0]]
    p = x[np.asarray(shell)] - origin
    scale = np.max(abs(p))
    a, b, c = (p / scale).transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    inward = np.sum(normals * ((x[opposite] - origin) / scale - a), axis=1)
    normals *= np.sign(inward)[:, None]
    result = linprog(
        [0, 0, 0, -1],
        A_ub=np.c_[-normals, np.ones(len(shell))],
        b_ub=-np.sum(a * normals, axis=1),
        bounds=(None, None),
    )
    if result.success and result.x[3] > 0:
        return origin + scale * result.x[:3]
    return None


def _ribbon_floors(q, original, threshold):
    """Bin candidates at each old substandard quality for cumulative limits."""
    from scipy.sparse import coo_matrix

    floors = np.unique(q[original & (q < threshold)])
    bins = np.searchsorted(floors, q, side="right")
    ids = np.flatnonzero(bins < len(floors))
    rows = coo_matrix((np.ones(len(ids)), (bins[ids], ids)),
                      shape=(len(floors), len(q))).tocsc()
    return rows, rows @ original


def _subdivide_ribbon(x, cells, threshold, *, interior=()):
    """Choose tetrahedra jointly across neighbouring prisms with a fixed skin.

    Each column of the incidence matrix is the signed boundary of a
    positively oriented candidate. Matching the old boundary cancels
    interior faces and preserves the winding number everywhere off the
    faces. Positive orientation then gives single coverage inside and
    zero outside. Check face multiplicities and volume before sewing.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    previous, initial = _metrics(x[np.sort(cells, axis=1)])
    count = np.count_nonzero(initial < threshold)
    if not count or initial.min() <= 0:
        return cells
    neighbours = defaultdict(list)
    for i, cell in enumerate(cells):
        for face in _faces(cell):
            neighbours[face].append(i)
    # Two face crossings include the opposite corners of adjacent prisms.
    vertices = [set(row) for row in cells.tolist()]
    interior = tuple(interior)
    for host, vertex in interior:
        vertices[host].add(vertex)
    for _ in range(2):
        expanded = [row.copy() for row in vertices]
        for pair in neighbours.values():
            if len(pair) == 2:
                a, b = pair
                expanded[a].update(vertices[b])
                expanded[b].update(vertices[a])
        vertices = expanded
    choices = {tet for row in vertices for tet in combinations(sorted(row), 4)}
    tets = np.asarray(sorted(choices), dtype=np.int64)
    _, q = _metrics(x[tets])
    keep = q >= initial.min()
    tets, q = tets[keep], q[keep]
    index = {tuple(row): i for i, row in enumerate(tets)}
    original = np.zeros(len(tets), dtype=bool)
    original[[index[tuple(sorted(row))] for row in cells]] = True

    p = x[tets]
    signs = np.sign(np.linalg.det(p[:, 1:] - p[:, :1]))
    faces = tets[:, list(combinations(range(4), 3))].reshape(-1, 3)
    _, rows = np.unique(faces, axis=0, return_inverse=True)
    data = (signs[:, None] * [1, -1, 1, -1]).ravel()
    incidence = coo_matrix((data, (rows.ravel(), np.arange(len(data)) // 4))).tocsc()
    skin = incidence @ original

    # A single failed cell outweighs all tie-breaks combined. Prefer a
    # smaller quality deficit, then fewer changes to the original fill.
    deficit = np.maximum(0, 1 - q / threshold)
    cost = (q < threshold) + (deficit**2 + (~original) / len(q)) / (len(q) + 1)
    # With added vertices the optimiser could trade several marginal
    # failures for a few much worse slivers. Bound the count below every
    # original failing quality. A nonnegative slack carries spare capacity
    # from one bin to the next without a dense cumulative constraint.
    matrix, rhs = incidence, skin
    upper = np.ones(len(q))
    integer = np.ones(len(q))
    if interior:
        from scipy.sparse import bmat, diags

        bins, limits = _ribbon_floors(q, original, threshold)
        n = len(limits)
        carry = diags([np.ones(n), -np.ones(n - 1)], [0, -1], shape=(n, n))
        matrix = bmat([[incidence, None], [bins, carry]], format="csc")
        rhs = np.r_[skin, limits]
        cost = np.r_[cost, np.zeros(n)]
        upper = np.r_[upper, np.full(n, count)]
        integer = np.r_[integer, np.zeros(n)]
    result = milp(cost, integrality=integer, bounds=Bounds(0, upper),
                  constraints=LinearConstraint(matrix, rhs, rhs),
                  options={"mip_rel_gap": 0.0, "time_limit": 30.0})
    if result.x is None:
        return cells
    select = result.x[:len(q)] > 0.5
    if interior and np.any(np.cumsum(bins @ select - limits) > 0):
        return cells
    if np.count_nonzero(q[select] < threshold) >= count:
        return cells
    if not np.array_equal(incidence @ select, skin) or (abs(incidence) @ select > 2).any():
        raise RuntimeError("Invalid ribbon face pairing")
    new = tets[select]
    volume, _ = _metrics(x[new])
    if not np.isclose(volume.sum(), previous.sum(), rtol=1e-10, atol=0):
        raise RuntimeError("Ribbon subdivision changed the enclosed volume")
    # New vertices are optional. Every vertex in the old patch must survive.
    if not np.isin(np.unique(cells), new).all():
        return cells
    return new


def _reuse_vertices(x, cells, vertices, threshold):
    """Place enclosed free nodes at centroids with the best worst-child quality."""
    result = list(cells)
    saved = x[vertices].copy()
    faces = list(combinations(range(4), 3))
    for vertex in vertices:
        parents = np.asarray(result)
        centres = x[parents].mean(axis=1)
        triangles = parents[:, faces]
        points = np.broadcast_to(centres[:, None, None, :], (len(parents), 4, 1, 3))
        children = np.concatenate((x[triangles], points), axis=2)
        _, q = _metrics(children.reshape(-1, 4, 3))
        worst = q.reshape(-1, 4).min(axis=1)
        best = worst.argmax()
        if not worst[best] > threshold:
            x[vertices] = saved
            return None
        x[vertex] = centres[best]
        result.pop(best)
        result.extend((*face, vertex) for face in triangles[best])
    return result


class _Patch:
    """Mutable adjacency for the stars of the original low-quality vertices."""

    def __init__(self, dm, x, cells, targets, threshold, ribbon=None, steiner=False,
                 face_insertion=False, reusable=None):
        self.dm = dm
        self.threshold = threshold
        self.labels = [
            dm.getLabel(name)
            for name in (dm.getLabelName(i) for i in range(dm.getNumLabels()))
            if name not in _TOPOLOGY_LABELS
        ]
        self.v0 = dm.getDepthStratum(0)[0]
        self.c0 = dm.getHeightStratum(0)[0]
        self.shared = ps._shared_point_flags(dm)[self.v0 - dm.getChart()[0] :][: len(x)]
        self.nv = len(x)
        self.nc = len(cells)
        self.x = np.empty((len(x) + len(targets) + 1, 3))
        self.x[: len(x)] = x
        self.next_vertex = len(x)
        self.next_cell = len(cells)
        self.cells = {}
        self.faces = defaultdict(set)
        self.edges = defaultdict(set)
        self.regions = {}
        self.removed = []
        self.protected = {}
        incident = np.isin(cells, np.unique(cells[targets])).any(axis=1)
        self.reusable = reusable
        if reusable is not None:
            incident = np.isin(cells, np.unique(cells[incident])).any(axis=1)
            self.incidence = np.bincount(cells.ravel(), minlength=len(x))
        for i in np.flatnonzero(incident):
            self.add(i, tuple(cells[i]))
        if face_insertion:
            for i in targets:
                if i in self.cells:
                    self._fill_from_face(i)
            return
        if ribbon is not None:
            self.subdivide(ribbon, set(targets) if steiner else None)
            return
        for i in reversed(targets):
            if i in self.cells:
                self.repair(i)
        # A neighbouring repair can expose a new admissible edge ring.
        pending = set(targets).intersection(self.cells)
        while pending:
            for i in sorted(pending, reverse=True):
                if i in self.cells:
                    self.repair(i)
            remaining = pending.intersection(self.cells)
            if len(remaining) == len(pending):
                break
            pending = remaining

    def _interior_subdivision(self, old, hosts):
        """Consider one strictly interior point per poor cell in each search."""
        corners = self.x[old]
        if not len(hosts):
            return old
        # Positive barycentric weights keep each proposal strictly inside
        # its host, including close to the trench and on a curved ribbon.
        p = corners[hosts]
        centres = p.mean(axis=1)
        distance = np.linalg.norm(p[:, :, None] - p[:, None, :], axis=-1)
        remote = p[np.arange(len(p)), distance.sum(axis=2).argmax(axis=1)]
        start = self.next_vertex
        stop = start + len(hosts)
        for candidate in (centres, (4 * centres + remote) / 5):
            self.x[start:stop] = candidate
            new = _subdivide_ribbon(self.x, old, self.threshold,
                                    interior=zip(hosts, range(start, stop)))
            if new is not old:
                return new
        return old

    def subdivide(self, selected, steiner_targets):
        """Keep each cell region and each side of the labelled sheet separate."""
        remaining = {i for i in self.cells if selected[i]
                     and not self.shared[list(self.cells[i])].any()}
        while remaining:
            seed = min(remaining)
            region = self.region(seed)
            remaining.remove(seed)
            group = [seed]
            # Bound the size of each binary problem on very long ribbons.
            for i in group:
                for face in _faces(self.cells[i]):
                    if self.labelled(face):
                        continue
                    for j in self.faces[face] & remaining:
                        if self.region(j) == region and len(group) < 512:
                            remaining.remove(j)
                            group.append(j)
            old = np.array([sorted(self.cells[i]) for i in group])
            # A patch wrapping around the end of a labelled slit must not
            # erase that internal face or an independently labelled edge.
            faces = Counter(f for row in old for f in _faces(row))
            if any(self.labelled(f) for f, n in faces.items() if n == 2):
                continue
            if steiner_targets is not None:
                hosts = [k for k, i in enumerate(group) if i in steiner_targets]
                new = self._interior_subdivision(old, hosts)
            else:
                new = _subdivide_ribbon(self.x, old, self.threshold)
            if new is old:
                continue
            edges = {e for row in old for e in _edges(row)}
            updated = {e for row in new for e in _edges(row)}
            if any(self.labelled(e) for e in edges - updated):
                continue
            if any(self.edges[e] or len(self.dm.getJoin([int(v + self.v0) for v in e]))
                   for e in updated - edges if max(e) < self.nv):
                continue
            # Compact accepted proposals before rebuilding the DMPlex. A
            # discarded candidate must never become an isolated mesh point.
            added = new >= self.next_vertex
            used, inverse = np.unique(new[added], return_inverse=True)
            stop = self.next_vertex + len(used)
            self.x[self.next_vertex:stop] = self.x[used]
            new[added] = self.next_vertex + inverse
            self.next_vertex = stop
            self.commit(group, new)

    def add(self, i, cell):
        self.cells[i] = cell
        for face in _faces(cell):
            self.faces[face].add(i)
        for edge in _edges(cell):
            self.edges[edge].add(i)

    def region(self, i):
        if i not in self.regions:
            self.regions[i] = tuple(label.getValue(self.c0 + int(i)) for label in self.labels)
        return self.regions[i]

    def labelled(self, vertices):
        if max(vertices) >= self.nv:
            return False
        if vertices not in self.protected:
            joined = self.dm.getFullJoin([int(v + self.v0) for v in vertices])
            self.protected[vertices] = any(
                label.getValue(int(q)) >= 0 for q in joined for label in self.labels
            )
        return self.protected[vertices]

    def replace(self, old, shell, new, point=None):
        """Accept only a complete, volume-conserving fill without hidden vertices."""
        if point is not None:
            self.x[self.next_vertex] = point
        old_cells = [self.cells[i] for i in old]
        enclosed = sorted({v for cell in old_cells for v in cell} - {v for f in shell for v in f})
        if enclosed:
            if self.reusable is None or point is None:
                return False
            # Require complete stars, including cells outside the search patch.
            for v in enclosed:
                if v >= self.nv or not self.reusable[v] or self.labelled((v,)):
                    return False
                if sum(v in cell for cell in old_cells) != self.incidence[v]:
                    return False
                if any(v in cell for j, cell in self.cells.items() if j not in old):
                    return False
        boundary = Counter(e for f in shell for e in _edges(f))
        if any(n != 2 for n in boundary.values()) or ps._pinched_shell_vertices(
            list(enumerate(shell))
        ):
            return False
        interior = {e for cell in old_cells for e in _edges(cell)} - boundary.keys()
        if any(self.labelled(e) for e in interior):
            return False
        volume, quality = _metrics(self.x[np.asarray(new)])
        previous = _metrics(self.x[np.asarray(old_cells)])[0].sum()
        if not np.all(quality > self.threshold) or abs(volume.sum() - previous) > 1e-10 * previous:
            return False
        if enclosed:
            new = _reuse_vertices(self.x, new, enclosed, self.threshold)
            if new is None:
                return False
        self.commit(old, new)
        if point is not None:
            self.next_vertex += 1
        return True

    def commit(self, old, new):
        """Apply an accepted subdivision within one cell region."""
        region = self.region(next(iter(old)))
        for i in old:
            cell = self.cells.pop(i)
            for f in _faces(cell):
                self.faces[f].remove(i)
            for e in _edges(cell):
                self.edges[e].remove(i)
            if i < self.nc:
                self.removed.append(i)
        for cell in new:
            self.add(self.next_cell, cell)
            self.regions[self.next_cell] = region
            self.next_cell += 1

    def _fill_from_face(self, i):
        """Look for a new apex on the cell side of a protected triangle."""
        for face in _faces(self.cells[i]):
            if not self.labelled(face):
                continue
            p = self.x[list(face)]
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            opposite = next(v for v in self.cells[i] if v not in face)
            normal *= np.sign(normal @ (self.x[opposite] - p[0])) / np.linalg.norm(normal)
            lengths = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
            tip = p[(lengths.argmin() + 2) % 3]
            base = (p.sum(axis=0) - tip) / 2
            # Search along the longest median of a thin face. Scale the
            # distance from the face by its diameter, independent of units.
            for height in (0.2, 0.15, 0.25, 0.1, 0.3, 0.4, 0.5, 0.075, 0.35, 0.6):
                offset = height * lengths.max() * normal
                for fraction in (0.5, 0.6, 0.7, 0.4, 0.8, 0.3, 0.9, 0.2):
                    point = base + fraction * (tip - base) + offset
                    if self._grow_cone(i, point):
                        return True
        return False

    def _grow_cone(self, i, point):
        """Expand across faces whose cones are inverted or below the quality floor."""
        old = {i}
        while len(old) <= 48:
            shell = []
            opposite = []
            for j in sorted(old):
                cell = self.cells[j]
                if any(self.shared[v] for v in cell if v < self.nv):
                    return False
                for f in _faces(cell):
                    if len(self.faces[f] & old) == 2:
                        if self.labelled(f):
                            return False
                        continue
                    shell.append(f)
                    opposite.append(next(v for v in cell if v not in f))
            p = self.x[np.asarray(shell)]
            a, b, c = p.transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            inside = np.sum(normal * (self.x[opposite] - a), axis=1)
            proposed = np.sum(normal * (point - a), axis=1)
            self.x[self.next_vertex] = point
            new = [(*f, self.next_vertex) for f in shell]
            _, q = _metrics(self.x[np.asarray(new)])
            failed = np.flatnonzero((inside * proposed <= 0) | (q <= self.threshold))
            if not len(failed):
                return self.replace(old, shell, new, point)
            extra = set()
            for k in failed:
                f = shell[k]
                if self.labelled(f) or len(self.faces[f]) != 2:
                    return False
                extra.update(self.faces[f] - old)
            if any(self.region(j) != self.region(i) for j in extra):
                return False
            old.update(extra)
        return False

    def repair(self, i):
        """Replace a three-cell ring directly or cone a small cavity to a new point."""
        layer = []
        for edge in _edges(self.cells[i]):
            ring = self.edges[edge]
            if self.labelled(edge) or len(ring) < 3:
                continue
            # Open fans touch the exterior. Every radial face must be paired.
            radial = {f for j in ring for f in _faces(self.cells[j]) if set(edge) <= set(f)}
            if any(len(self.faces[f]) != 2 or self.labelled(f) for f in radial):
                continue
            layer.append(set(ring))
        seen = set()
        # Limit each local search to three additional face neighbours.
        for depth in range(4):
            following = []
            for old in layer:
                key = frozenset(old)
                if key in seen:
                    continue
                seen.add(key)
                if any(self.region(j) != self.region(i) for j in old):
                    continue
                vertices = {v for j in old for v in self.cells[j]}
                if any(self.shared[v] for v in vertices if v < self.nv):
                    continue
                counts = Counter(f for j in sorted(old) for f in _faces(self.cells[j]))
                if any(self.labelled(f) for f, n in counts.items() if n == 2):
                    continue
                shell = [f for f, n in counts.items() if n == 1]
                if depth == 0 and len(old) == 3:
                    axis = set.intersection(*(set(self.cells[j]) for j in old))
                    triangle = tuple(sorted(vertices - axis))
                    if len(axis) == 2 and len(triangle) == 3 and not self.faces[triangle]:
                        joined = (
                            self.dm.getFullJoin([int(v + self.v0) for v in triangle])
                            if max(triangle) < self.nv
                            else []
                        )
                        if not len(joined) and self.replace(
                            old, shell, [(v, *triangle) for v in sorted(axis)]
                        ):
                            return
                opposite = []
                for f in shell:
                    j = next(iter(self.faces[f] & old))
                    opposite.append(next(iter(set(self.cells[j]) - set(f))))
                point = _interior_point(self.x, shell, opposite)
                if point is not None and self.replace(
                    old, shell, [(*f, self.next_vertex) for f in shell], point
                ):
                    return
                if depth < 3:
                    for f in shell:
                        if not self.labelled(f):
                            following.extend(old | {j} for j in self.faces[f] - old)
            layer = following


def _improve_exterior(mesh, label, value, threshold, verbose):
    """Alternate face insertion with a fixed-vertex search, then smooth free nodes."""
    for stage in ("insert", "reconnect", "insert", "smooth", "reuse"):
        protected = mesh.cells_labelled(label, value)
        if not mesh.dm.comm.tompi4py().allreduce(int(protected.any()), op=MPI.MAX):
            raise ValueError(f"No cells carry the requested ribbon label {label!r} ({value})")
        mesh = _improve(mesh, threshold, verbose, smooth=stage == "smooth",
                        ribbon=~protected, face_insertion=stage in ("insert", "reuse"),
                        reuse=stage == "reuse")
    return mesh


def _improve(mesh, threshold, verbose, smooth, ribbon=None, steiner=False,
             face_insertion=False, reuse=False):
    from underworld3.utilities.tetrahedral_smoothing import _fixed_vertices, _smooth
    from underworld3.utilities.fault_split import (
        _track_fault_records,
        _carried_fault_records,
        _hand_on_fault_records,
    )

    if mesh.dim != 3 or not mesh.dm.isSimplex() or mesh.dm.getCoordinateDim() != 3:
        raise ValueError("Quality repair requires a volume mesh of tetrahedra.")
    if not 0 < threshold < 1:
        raise ValueError("min_scaled_jacobian must be between zero and one.")
    dm, tracked = _track_fault_records(mesh)
    comm = dm.comm.tompi4py()
    cells = ps._tet_vertices(dm)
    x = ps._coords(dm)[: dm.getDepthStratum(0)[1] - dm.getDepthStratum(0)[0]]
    quality = np.empty(len(cells))
    for start in range(0, len(cells), 65536):
        block = slice(start, start + 65536)
        quality[block] = _metrics(x[cells[block]])[1]
    targets = np.flatnonzero(quality < threshold)
    if ribbon is not None:
        targets = targets[ribbon[targets]]
    if not comm.allreduce(len(targets), op=MPI.SUM):
        return mesh
    fixed = _fixed_vertices(dm, len(x)) if smooth or reuse else None
    if fixed is not None and ribbon is not None:
        # Also protect any unlabelled vertices inside the excluded region.
        fixed[cells[~ribbon].ravel()] = True
    original = x
    failure = None
    try:
        if smooth:
            x = _smooth(x, cells, quality, fixed, threshold)
            targets = np.flatnonzero(quality < threshold)
            if ribbon is not None:
                targets = targets[ribbon[targets]]
        moved = np.any(x != original)
        # Edge rings cannot cross a region label. Only the fixed connectivity
        # search needs a subdivision mask after the target cells are selected.
        patch = _Patch(dm, x, cells, targets, threshold,
                       None if smooth else ribbon, steiner, face_insertion,
                       reusable=~fixed if reuse else None)
    except Exception as exc:
        # A rank-local failure must reach peers before the collective rebuild.
        failure = str(exc)
    for error in comm.allgather(failure):
        if error is not None:
            raise RuntimeError(f"Quality repair failed before rebuild: {error}")
    if not comm.allreduce(len(patch.removed) + int(moved), op=MPI.SUM):
        return mesh
    created = [j for j in patch.cells if j >= len(cells)]
    made = np.array([patch.cells[j] for j in created], dtype=np.int64).reshape(-1, 4)
    made[made >= len(x)] = len(x) - made[made >= len(x)] - 1
    placed = patch.x[len(x) : patch.next_vertex]
    new, _, _ = ps._rebuild_sewn(dm, patch.removed, [], made, placed,
                                  vertex_coords=patch.x[:len(x)])
    # All original vertices retain their local order in the rebuilt chart.
    coords = new.getCoordinatesLocal()
    coords.array.reshape(-1, 3)[:len(x)] = patch.x[:len(x)]
    new.setCoordinatesLocal(coords)
    first = len(cells) - len(patch.removed)
    for row, j in enumerate(created, first):
        for label, val in zip(patch.labels, patch.region(j)):
            if val >= 0:
                new.setLabelValue(label.getName(), row, int(val))
    records = None if tracked is None else _carried_fault_records(new, tracked, [])
    child = mesh._adopt_cut_child(
        new, mesh.boundaries, getattr(mesh, "_surface_info", {}), 2.0, verbose
    )
    if records is not None:
        _hand_on_fault_records(child, mesh, *records)
    return child
