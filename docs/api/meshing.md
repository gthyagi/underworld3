# Meshing

```{eval-rst}
.. automodule:: underworld3.meshing
   :no-members:
```

## Cartesian Meshes

### StructuredQuadBox

```{eval-rst}
.. autofunction:: underworld3.meshing.StructuredQuadBox
```

### UnstructuredSimplexBox

```{eval-rst}
.. autofunction:: underworld3.meshing.UnstructuredSimplexBox
```

### BoxInternalBoundary

```{eval-rst}
.. autofunction:: underworld3.meshing.BoxInternalBoundary
```

## Annulus Meshes

### Annulus

```{eval-rst}
.. autofunction:: underworld3.meshing.Annulus
```

### QuarterAnnulus

```{eval-rst}
.. autofunction:: underworld3.meshing.QuarterAnnulus
```

### SegmentofAnnulus

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentofAnnulus
```

### AnnulusWithSpokes

```{eval-rst}
.. autofunction:: underworld3.meshing.AnnulusWithSpokes
```

### AnnulusInternalBoundary

```{eval-rst}
.. autofunction:: underworld3.meshing.AnnulusInternalBoundary
```

### DiscInternalBoundaries

```{eval-rst}
.. autofunction:: underworld3.meshing.DiscInternalBoundaries
```

## Spherical Meshes

For tetrahedral shells, pass `in_memory=True` to transfer Gmsh nodes,
tetrahedra and physical groups directly to PETSc. Omit `filename`.
This skips intermediate MSH and HDF5 files. The default file path is unchanged.

```python
import underworld3 as uw

mesh = uw.meshing.SphericalShell(
    radiusInner=0.5, radiusOuter=1.0, cellSize=1/8,
    refinement=1, in_memory=True,
)
```

Rank zero builds the entire base mesh. PETSc distributes it, then refines
each tetrahedron into eight children per level. A nominal spacing of 1/16
in this example does not imply uniform edge lengths. Use a base that fits
on rank zero. The same option works with `SphericalShellInternalBoundary`
and `RegionalSphericalBox(simplex=True)`.

To measure creation without setting up a solver, run
`mpiexec -n 4 python scripts/sessions/spherical_mesh_only.py --case kramer --ranks 4`.
Use `--file` for the disk comparison. The reported hierarchy time includes
distribution. Peak resident memory includes imports and stops before validation.

### SphericalShell

```{eval-rst}
.. autofunction:: underworld3.meshing.SphericalShell
```

### CubedSphere

```{eval-rst}
.. autofunction:: underworld3.meshing.CubedSphere
```

### SegmentofSphere

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentofSphere
```

### SphericalShellInternalBoundary

```{eval-rst}
.. autofunction:: underworld3.meshing.SphericalShellInternalBoundary
```

## Geographic Meshes

Regional meshes defined using longitude/latitude coordinates.

### RegionalSphericalBox

```{eval-rst}
.. autofunction:: underworld3.meshing.RegionalSphericalBox
```

For a tetrahedral shell, use Cartesian samples to control the local edge
length. The sizes below are in Earth radii. A point on the equator at 0°
longitude requests 1 km edges, with growth capped at a 100 km target.

```python
import underworld3 as uw

mesh = uw.meshing.RegionalSphericalBox(
    SWcorner=[-5, -5], NEcorner=[5, 5], radiusInner=0.9, simplex=True,
    cellSize=100 / 6371, refinement_points=[[1, 0, 0]],
    refinement_sizes=1 / 6371, grading=0.3,
)
```

A size field guides generation. Measure the resulting edges before using
`mesh.add_conforming_sheet()`, which needs clearance for the entire region
it remeshes around the sheet.

### RegionalGeographicBox

```{eval-rst}
.. autofunction:: underworld3.meshing.RegionalGeographicBox
```

## Segmented Meshes

Meshes with internal segment boundaries for multi-region problems.

### SegmentedSphericalShell

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentedSphericalShell
```

### SegmentedSphericalSurface2D

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentedSphericalSurface2D
```

### SegmentedSphericalBall

```{eval-rst}
.. autofunction:: underworld3.meshing.SegmentedSphericalBall
```

## Faults and Internal Boundaries

Tools for creating meshes with fault surfaces and internal boundaries.

### FaultSurface

```{eval-rst}
.. autoclass:: underworld3.meshing.FaultSurface
   :members:
   :show-inheritance:
```

### FaultCollection

```{eval-rst}
.. autoclass:: underworld3.meshing.FaultCollection
   :members:
   :show-inheritance:
```

## Surfaces

Tools for working with surface meshes and embedded boundaries.

### Surface

```{eval-rst}
.. autoclass:: underworld3.meshing.Surface
   :members:
   :show-inheritance:
```

### SurfaceCollection

```{eval-rst}
.. autoclass:: underworld3.meshing.SurfaceCollection
   :members:
   :show-inheritance:
```

### SurfaceVariable

Variables defined on surface meshes.

```{eval-rst}
.. autoclass:: underworld3.meshing.SurfaceVariable
   :members:
   :show-inheritance:
```
