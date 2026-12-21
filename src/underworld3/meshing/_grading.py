"""Distance-based target lengths for spherical meshes."""

import numpy as np


def _size_samples(refinement_points, refinement_sizes, cellSize, grading):
    """Validate on all ranks before Gmsh starts on the root rank."""
    samples = np.asarray(refinement_points, dtype=float)
    if (samples.ndim != 2 or samples.shape[1] != 3 or not len(samples)
            or not np.isfinite(samples).all()):
        raise ValueError("refinement_points must be a nonempty finite (N, 3) array")
    sizes = np.broadcast_to(np.asarray(refinement_sizes, dtype=float), (len(samples),))
    if not np.isfinite(cellSize) or not np.all((sizes > 0) & (sizes < cellSize)):
        raise ValueError("Each refinement size must lie between zero and cellSize")
    if not np.isfinite(grading) or grading <= 0:
        raise ValueError("grading must be finite and positive")
    return samples, sizes


def _set_size_field(kernel, points, sizes, far, grading):
    """Grade the tetrahedra by distance to each group of equal-size samples."""
    import gmsh

    # Samples guide the mesh without imposing a vertex or a fault constraint.
    tags = np.array([kernel.addPoint(*point) for point in points])
    kernel.synchronize()
    field = gmsh.model.mesh.field
    fields = []
    for size in np.unique(sizes):
        distance = field.add("Distance")
        field.setNumbers(distance, "PointsList", tags[sizes == size])
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", distance)
        field.setNumber(threshold, "SizeMin", size)
        field.setNumber(threshold, "SizeMax", far)
        field.setNumber(threshold, "DistMin", size)
        field.setNumber(threshold, "DistMax", size + (far - size) / grading)
        fields.append(threshold)

    minimum = field.add("Min")
    field.setNumbers(minimum, "FieldsList", fields)
    field.setAsBackgroundMesh(minimum)
    # Prevent small surface elements imposing their size throughout the volume.
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", far)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
