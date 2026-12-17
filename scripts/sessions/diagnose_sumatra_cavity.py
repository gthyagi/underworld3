# %% Inspect the saved Sumatra background in a serial UW3 kernel (Python 3.12+).
from pathlib import Path
import os
import inspect
import sys

import numpy as np
import pyvista as pv
from underworld3.utilities import place_surface as ps
from petsc4py import PETSc

# Run from the mesh project, or set SUMATRA_MESH_ROOT to its directory.
root = Path(os.environ.get("SUMATRA_MESH_ROOT", Path.cwd())).expanduser()
source = Path(os.environ.get("SUMATRA_MESH_DIR", root / "output/sumatra_global_0.25deg")).expanduser()
out = root / "output/sumatra_cavity" / source.name
if not all((source / file).is_file() for file in ("refined.vtu", "slab.vtk")):
    raise FileNotFoundError(f"Generate refined.vtu and slab.vtk in {source} first.")
out.mkdir(parents=True, exist_ok=True)
# Match the coarse test mesh. Legacy and native-resolution runs require clearance.
fixed_wall = source.name.endswith("_0.25deg")
R = 6371.0

# %% Undo VTK's tetrahedron ordering and check that IDs survive the round trip.
grid = pv.read(source / "refined.vtu")
slab = pv.read(source / "slab.vtk")
xyz = grid.points.copy()
tet = grid.cells_dict[pv.CellType.TETRA].astype(PETSc.IntType)
tet[:, [0, 1]] = tet[:, [1, 0]]
dm = PETSc.DMPlex().createFromCellList(3, tet, xyz, interpolate=True, comm=PETSc.COMM_SELF)
cells = ps._tet_vertices(dm)
assert np.array_equal(ps._coords(dm)[:len(xyz)], xyz)
assert np.array_equal(np.sort(cells), np.sort(tet))
del grid, tet
shared = ps._shared_point_flags(dm).astype(bool)
wall = ps._true_wall_vertex_mask(dm, len(xyz))
h, _ = ps._vertex_h_3d(dm, cells, len(xyz))


# %% Observe UW3 without changing its repair decisions.
def diagnose(clearance):
    close = ps._closed_shell_3d
    lines, start = inspect.getsourcelines(close)
    # Both growth paths reach the held-cell check. Success exits just before it.
    growth = start + next(i for i, s in enumerate(lines) if "if (grow & held)" in s)
    finish = start + next(i for i, s in enumerate(lines) if "if not grow.any()" in s)
    history, defects = [], []
    state = {}
    mon = sys.monitoring
    tool = next(i for i in range(5, -1, -1) if mon.get_tool(i) is None)

    def returned(code, offset, value):
        if code is ps._pinched_shell_vertices.__code__:
            state["pins"] = value
        else:
            state["enclosed"] = int(value.sum())

    def observe(code, line):
        if line not in (growth, finish):
            return mon.DISABLE
        local = sys._getframe(1).f_locals
        grow, drop = local["grow"], local["drop"]
        if line == finish and grow.any():
            return
        step = len(history) + 1
        edges = local["bad"]
        pins = state.pop("pins", [])
        added = np.count_nonzero(grow & ~drop)
        history.append((step, drop.sum(), added, len(edges), len(pins), state.pop("enclosed", 0)))
        print(clearance, *history[-1], flush=True)
        for a, b in edges:
            defects.append((step, a, b, local["edge_count"][a, b]))
        for a in pins:
            defects.append((step, a, a, 0))
        if pins or edges:
            ids = pins or np.unique(edges)
            faces = local["triples"]
            state["last_patch"] = faces[np.isin(faces, ids).any(axis=1)]

    mon.use_tool_id(tool, "Sumatra shell trace")
    try:
        mon.register_callback(tool, mon.events.LINE, observe)
        mon.register_callback(tool, mon.events.PY_RETURN, returned)
        mon.set_local_events(tool, close.__code__, mon.events.LINE)
        for helper in (ps._pinched_shell_vertices, ps._enclosed_kept_cells):
            mon.set_local_events(tool, helper.__code__, mon.events.PY_RETURN)
        ps._carve_cavity_3d(dm, xyz, cells, slab.points, slab.regular_faces,
                            clearance, set(), h, wall, shared,
                            open_near=wall if fixed_wall else None)
    finally:
        mon.set_local_events(tool, close.__code__, 0)
        for helper in (ps._pinched_shell_vertices, ps._enclosed_kept_cells):
            mon.set_local_events(tool, helper.__code__, 0)
        for event in (mon.events.LINE, mon.events.PY_RETURN):
            mon.register_callback(tool, event, None)
        mon.free_tool_id(tool)

    tag = f"{clearance:.2f}"
    np.savetxt(out / f"rounds_{tag}.csv", history, fmt="%d", delimiter=",",
               header="round,cavity_tets,added_tets,bad_edges,pinches,enclosed_tets", comments="")
    records = np.array(defects, dtype=int).reshape(-1, 4)
    positions = xyz[records[:, 1:3]].mean(axis=1)
    radius = np.linalg.norm(positions, axis=1)
    lon = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))
    lat = np.degrees(np.arcsin(positions[:, 2] / radius))
    np.savetxt(out / f"contacts_{tag}.csv", np.c_[records, lon, lat, R * (1 - radius)],
               fmt=["%d"] * 4 + ["%.6f"] * 3, delimiter=",", comments="",
               header="round,vertex_a,vertex_b,edge_faces,lon_deg,lat_deg,depth_km")
    return records, positions, state.get("last_patch")


# %% Run both clearances independently. No tetrahedra are remeshed or saved.
runs = {0.30: diagnose(0.30)}
try:
    runs[0.45] = diagnose(0.45)
except RuntimeError as error:
    # A wider comparison cavity can reach the free surface near the trench.
    if "cavity reached the domain wall" not in str(error):
        raise
    print(f"Clearance 0.45 rejected: {error}")

# %% Save rotatable scenes and matching static previews.
ink = "#19354c"
red = "#df382d"
blue = "#1779a0"


def export(plot, name):
    plot.screenshot(out / f"{name}.png")
    plot.trame.export_html(out / f"{name}.html")
    if plot.notebook:
        plot.show(jupyter_backend="html")
    plot.close()


def orient(plot, centre, direction, scale):
    plot.set_background("#f5f8fa")
    plot.camera_position = [centre + direction * scale * 5, centre, (0, 0, 1)]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = scale
    plot.reset_camera_clipping_range()


# %% Compare early and late contacts on the original slab. North is up.
plot = pv.Plotter(off_screen=True, window_size=(1300, 1050))
plot.add_mesh(slab, color="#aec6d6", opacity=0.55, lighting=False)
records, positions, _ = runs[0.30]
if len(positions):
    plot.add_points(positions, color=blue, point_size=5, render_points_as_spheres=True)
plot.add_text("Sumatra Slab2   /   Cavity contacts", position=(32, 972), font_size=21, color=ink)
plot.add_text("0.30    /    All contacts", position=(608, 884), font_size=13, color=blue)
direction = slab.points.mean(axis=0)
direction /= np.linalg.norm(direction)
orient(plot, np.array(slab.center), direction, 0.39)
for c, color, y in [(0.30, red, 823), (0.45, "#7126af", 762)]:
    if c not in runs:
        continue
    events, points, _ = runs[c]
    if len(events):
        last = events[:, 0].max()
        late = points[events[:, 0] == last]
        plot.add_points(late, color=color, point_size=22, render_points_as_spheres=True)
        label = f"Final repair {last}"
        centre = late.mean(axis=0)
        lon = np.degrees(np.arctan2(centre[1], centre[0]))
        lat = np.degrees(np.arcsin(centre[2] / np.linalg.norm(centre)))
        place = f"{abs(lon):.1f} {'E' if lon >= 0 else 'W'}   {abs(lat):.1f} {'N' if lat >= 0 else 'S'}"
        plot.add_text(f"{c:.2f}   /   {label}   /   {place}", position=(608, y),
                      font_size=13, color=color)
export(plot, "overview")

# %% Show just the shell triangles at the last repair.
# A pinch joins separate fans at a point. A bad edge joins four faces along a line.
def detail(clearance, index):
    events, positions, faces = runs[clearance]
    step = events[:, 0].max()
    event = np.flatnonzero(events[:, 0] == step)[index]
    _, a, b, count = events[event]
    centre = positions[event]
    faces = faces[(faces == a).any(axis=1) & (faces == b).any(axis=1)]
    ids, local = np.unique(faces.ravel(), return_inverse=True)
    points = (xyz[ids] - centre) * R
    skin = pv.PolyData.from_regular_faces(points, local.reshape(-1, 3))
    scale = np.linalg.norm(points, axis=1).max()
    view = centre / np.linalg.norm(centre)
    plot = pv.Plotter(off_screen=True, window_size=(1100, 840))
    # Classify fans after removing the common point from the connectivity test.
    colors = ["#408daf", "#de9e38", "#658656", "#9065ac"]
    remaining = set(range(len(faces)))
    group = 0
    while remaining:
        fan = [remaining.pop()]
        for face in fan:
            outer = set(faces[face]) - {a, b}
            adjacent = {i for i in remaining if outer.intersection(faces[i])}
            fan.extend(adjacent)
            remaining -= adjacent
        plot.add_mesh(skin.extract_cells(fan), color=colors[group % len(colors)],
                      opacity=0.65, show_edges=True, edge_color=ink, line_width=2, lighting=False)
        group += 1
    if a == b:
        title = "Pinched vertex"
        plot.add_mesh(pv.Sphere(radius=0.044 * scale), color=red)
    else:
        title = f"{count} faces sharing one edge"
        line = (xyz[[a, b]] - centre) * R
        plot.add_mesh(pv.Line(*line).tube(radius=0.023 * scale), color=red)
        axis = line[1] / np.linalg.norm(line[1])
        view -= axis * (view @ axis)
        view /= np.linalg.norm(view)
    lon = np.degrees(np.arctan2(centre[1], centre[0]))
    lat = np.degrees(np.arcsin(centre[2] / np.linalg.norm(centre)))
    depth = R * (1 - np.linalg.norm(centre))
    plot.add_text(f"{title}   /   Round {step}   /   Clearance {clearance:.2f}",
                  color=ink, font_size=18)
    plot.add_text(f"Longitude {lon:.3f}     Latitude {lat:.3f}     {depth:.1f} km deep",
                  position="lower_left", color=ink, font_size=15)
    orient(plot, np.zeros(3), view, 1.18 * scale)
    export(plot, f"contact_{clearance:.2f}_{index + 1}")


for clearance, (events, _, _) in runs.items():
    if not len(events):
        continue
    for index in range(np.count_nonzero(events[:, 0] == events[:, 0].max())):
        detail(clearance, index)
