#!/usr/bin/env python3
"""Build authentic tool and camera meshes for B601-DM and SO-ARM101.

Converts authentic CAD/STL/STEP models into:
- public/models/b601dm_meshes/tools.bin (rbm1 layout)
- public/models/b601dm_meshes/tools_manifest.json
- public/models/b601dm_meshes/B601_Cup_Ring_Finger_L.step
- public/models/b601dm_meshes/B601_Cup_Ring_Finger_R.step
- Diagnostic multi-view plot: verify_cad_assemblies.png

Can orchestrate offline Python environments for CadQuery, build123d, and Meshoptimizer.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

PYTHON_BUILD123D = os.environ.get("PYTHON_BUILD123D", sys.executable)
PYTHON_CADQUERY = os.environ.get("PYTHON_CADQUERY", sys.executable)
PYTHON_MESHOPT = os.environ.get("PYTHON_MESHOPT", sys.executable)

SCRATCH_DIR = Path(os.environ.get("MESH_SCRATCH_DIR", "/tmp/rebot-mesh-scratch"))
OUT_MODELS = REPO / "public/models/b601dm_meshes"

MOUNT_R = np.array([
    [0.019295, 0.011947, 0.999742],
    [0.999811, 0.002170, -0.019322],
    [-0.0024, 0.999926, -0.011903],
])
MOUNT_P_MM = np.array([-120.1, 0.3, 45.0])

TOL_M = 0.0003  # 0.3 mm in meters


# =====================================================================
# SUBPROCESS WORKERS
# =====================================================================

def run_cadquery_worker(out_npz_path: str) -> None:
    """Invoked under PYTHON_CADQUERY to extract parametric eoat shapes."""
    sys.path.insert(0, f"{os.environ.get('REBOT_WORKSPACE_DIR', str(REPO.parent / 'rebot-arm-workspace'))}/dist/eoat_sd_ca300l")
    os.environ["EOAT_VARIANT"] = "B"
    import eoat as E
    import trimesh

    def to_mesh(solid, tol=0.03, ang=0.1):
        v, f = solid.tessellate(tol, ang)
        pts = np.array([[p.x, p.y, p.z] for p in v], dtype=np.float32)
        return pts, np.array(f, dtype=np.uint32)

    rail_v, rail_f = to_mesh(E.rail())
    sp = E.springs(0)
    sp0_v, sp0_f = to_mesh(sp[0])
    sp1_v, sp1_f = to_mesh(sp[1])
    # merge springs
    sp_v = np.vstack([sp0_v, sp1_v])
    sp_f = np.vstack([sp0_f, sp1_f + len(sp0_v)])

    sw_v, sw_f = to_mesh(E.switch_body())
    sd_v, sd_f = to_mesh(E.screwdriver(0))
    carr_v, carr_f = to_mesh(E.carriage_block(0))
    # merge housing + carriage block
    dh_v = np.vstack([sd_v, carr_v])
    dh_f = np.vstack([sd_f, carr_f + len(sd_v)])

    bit_v, bit_f = to_mesh(E.bit(0))

    np.savez_compressed(
        out_npz_path,
        rail_v=rail_v, rail_f=rail_f,
        springs_v=sp_v, springs_f=sp_f,
        switch_v=sw_v, switch_f=sw_f,
        housing_v=dh_v, housing_f=dh_f,
        bit_v=bit_v, bit_f=bit_f,
    )


def run_meshopt_worker(in_npz_path: str, out_npz_path: str) -> None:
    """Invoked under PYTHON_MESHOPT to simplify, reorder cache, and renumber vertices."""
    import meshoptimizer as mo
    import trimesh

    data = np.load(in_npz_path)
    out_dict = {}

    for k in data.files:
        if not k.endswith("_v"):
            continue
        stem = k[:-2]
        v_in = data[f"{stem}_v"]
        f_in = data[f"{stem}_f"]
        tol_val = data[f"{stem}_tol"] if f"{stem}_tol" in data else TOL_M
        tol = float(np.asarray(tol_val).flat[0])

        m = trimesh.Trimesh(v_in, f_in, process=True)
        trimesh.repair.fix_normals(m)
        if m.is_watertight and m.volume < 0:
            m.invert()

        v = np.ascontiguousarray(m.vertices, dtype=np.float32)
        idx = np.ascontiguousarray(m.faces.reshape(-1), dtype=np.uint32)
        out_idx = np.zeros_like(idx)

        n = mo.simplify(out_idx, idx, v, target_index_count=0, target_error=tol, options=mo.SIMPLIFY_ERROR_ABSOLUTE)
        tri = np.zeros(n, dtype=np.uint32)
        mo.optimize_vertex_cache(tri, out_idx[:n].copy(), vertex_count=len(v))

        # First-use renumbering, drop unused vertices
        order, first = np.unique(tri, return_index=True)
        used = order[np.argsort(first)]
        remap = np.empty(len(v), dtype=np.int64)
        remap[used] = np.arange(len(used))

        out_v = v[used]
        out_f = remap[tri].reshape(-1, 3).astype(np.uint32)

        m_out = trimesh.Trimesh(out_v, out_f, process=False)
        trimesh.repair.fix_normals(m_out)
        if m_out.is_watertight and m_out.volume < 0:
            m_out.invert()
        out_v = np.ascontiguousarray(m_out.vertices, dtype=np.float32)
        out_f = np.ascontiguousarray(m_out.faces, dtype=np.uint32)

        out_dict[f"{stem}_v"] = out_v
        out_dict[f"{stem}_f"] = out_f

    np.savez_compressed(out_npz_path, **out_dict)


# =====================================================================
# GEOMETRY GENERATORS & EXTRACTORS (Runs under PYTHON_BUILD123D)
# =====================================================================

def deviation_mm(v_orig, f_orig, v_simp, f_simp, n: int = 5000) -> tuple[float, float]:
    """Sample surface and compute distance via cKDTree without rtree dependency."""
    import scipy.spatial
    import trimesh

    m1 = trimesh.Trimesh(v_orig, f_orig, process=False)
    m2 = trimesh.Trimesh(v_simp, f_simp, process=False)

    p_a, _ = trimesh.sample.sample_surface(m1, n, seed=0)
    p_b, _ = trimesh.sample.sample_surface(m2, n, seed=0)

    d_a, _ = scipy.spatial.cKDTree(p_b).query(p_a)
    d_b, _ = scipy.spatial.cKDTree(p_a).query(p_b)
    d = np.concatenate([d_a, d_b]) * 1000.0
    return float(np.percentile(d, 99)), float(d.max())


def transform_link6_to_endlink(v_link6_mm: np.ndarray) -> np.ndarray:
    """Transform link6 mm coordinates to end_link meters."""
    # Rotate +90 deg about +Z_link6: (x, y, z)_rot = (-y, x, z)
    v_rot = np.column_stack([-v_link6_mm[:, 1], v_link6_mm[:, 0], v_link6_mm[:, 2]])
    v_rot_m = v_rot / 1000.0
    # URDF joint6 -> end_link inverse
    R_urdf = np.array([[-0., -0., 1.], [0., -1., -0.], [1., 0., 0.]])
    p_urdf = np.array([0, 0, 0.15539])
    v_endlink = (R_urdf.T @ (v_rot_m - p_urdf).T).T
    return v_endlink


def create_suction_hardware_and_bellows(is_left: bool = True):
    """Create brass buffer stem, hex clamping nuts, spring, and bellows cup in finger frame."""
    import trimesh

    y_sign = 1.0 if is_left else -1.0
    y_center = y_sign * 0.018

    # 1. Brass buffer stem: M10 threaded rod along +X from -0.040 to -0.010 m
    stem = trimesh.creation.cylinder(
        radius=0.005, height=0.030, sections=24,
        transform=trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
    )
    stem.apply_translation([-0.025, y_center, 0.0])

    # 2. Hex clamping nuts: 2x 17mm hex nuts (radius 0.0098 m) at -0.038 and -0.028 m
    nuts = []
    for x_nut in (-0.038, -0.028):
        nut = trimesh.creation.cylinder(
            radius=0.0098, height=0.0035, sections=6,
            transform=trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        )
        nut.apply_translation([x_nut, y_center, 0.0])
        nuts.append(nut)

    # 3. Buffer coil spring: from -0.026 to -0.010 m
    spring_body = trimesh.creation.cylinder(
        radius=0.0065, height=0.015, sections=16,
        transform=trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
    )
    spring_body.apply_translation([-0.018, y_center, 0.0])

    hw = stem + nuts[0] + nuts[1] + spring_body

    # 4. Multi-rib silicone bellows cup: lathe from x = -0.012 to x = 0.000 m
    # radius at x=-0.012 is 6mm, expands to 11mm, then lip dia 20mm (r 10mm) at x=0
    prof = [
        [0.004, -0.012], [0.008, -0.012],
        [0.011, -0.009], [0.007, -0.007],
        [0.011, -0.004], [0.008, -0.002],
        [0.0105, 0.000], [0.009, 0.000], [0.002, -0.002]
    ]
    # create lathe mesh by revolving around X axis
    n_seg = 32
    theta = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    verts = []
    for r, x in prof:
        for th in theta:
            verts.append([x, y_center + r * np.cos(th), r * np.sin(th)])
    verts = np.array(verts, dtype=np.float32)

    faces = []
    n_p = len(prof)
    for i in range(n_p - 1):
        for j in range(n_seg):
            j_next = (j + 1) % n_seg
            a = i * n_seg + j
            b = i * n_seg + j_next
            c = (i + 1) * n_seg + j_next
            d = (i + 1) * n_seg + j
            faces.append([a, b, c])
            faces.append([a, c, d])

    bellows = trimesh.Trimesh(verts, np.array(faces, dtype=np.uint32), process=True)

    return hw, bellows


def build_cup_ring_fingers_step():
    """Build authentic manufacturable B-Rep STEP models for B601 Cup Ring Finger L and R."""
    import build123d as bd

    # Carriage mounting flange (in mm, finger_left frame):
    # x in [-64.8, -52.0], y in [5.15, 31.35], z in [-16.75, 16.75]
    flange = bd.Box(12.8, 26.2, 33.5, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.CENTER)).located(
        bd.Location((-64.8, 5.15, 0.0))
    )

    RO, RI, H = 29.5, 25.0, 15.0
    center_x = 22.0
    outer_cyl = bd.Cylinder(RO, H, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER)).located(bd.Location((center_x, 0.0, 0.0)))
    inner_cyl = bd.Cylinder(RI, H + 2.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER)).located(bd.Location((center_x, 0.0, 0.0)))
    step_cyl = bd.Cylinder(26.2, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).located(bd.Location((center_x, 0.0, 5.5)))

    half_box = bd.Box(80.0, 40.0, 20.0, align=(bd.Align.CENTER, bd.Align.MIN, bd.Align.CENTER)).located(bd.Location((center_x, 0.0, 0.0)))
    ring = (outer_cyl - inner_cyl - step_cyl) & half_box

    # Crush stops meeting at y=0 when closed:
    rear_stop = bd.Box(6.0, 4.5, H, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.CENTER)).located(bd.Location((-7.5, 0.0, 0.0)))
    front_stop = bd.Box(6.0, 4.5, H, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.CENTER)).located(bd.Location((45.5, 0.0, 0.0)))
    ring = ring + rear_stop + front_stop

    # Tapered connecting beam:
    beam = bd.Box(50.0, 24.0, 33.5, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.CENTER)).located(
        bd.Location((-52.0, 5.5, 0.0))
    )
    t_ang = math.degrees(math.atan((16.75 - 7.5) / 40.0))
    cut_top = bd.Box(60.0, 40.0, 20.0, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)).located(
        bd.Location((-52.0, 18.25, 16.75), (0, t_ang, 0))
    )
    cut_bot = bd.Box(60.0, 40.0, 20.0, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MAX)).located(
        bd.Location((-52.0, 18.25, -16.75), (0, -t_ang, 0))
    )
    beam = (beam - cut_top - cut_bot) & bd.Box(60.0, 35.0, 35.0, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.CENTER)).located(bd.Location((-52.0, 5.0, 0.0)))

    jaw_L = flange + beam + ring

    # Counterbore screw holes:
    for z_hole in (-9.0, 9.0):
        cbore = bd.Cylinder(6.5 / 2, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX)).located(
            bd.Location((-52.0 + 0.01, 18.25, z_hole), (0, 90, 0))
        )
        thru = bd.Cylinder(3.4 / 2, 25.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER)).located(
            bd.Location((-58.0, 18.25, z_hole), (0, 90, 0))
        )
        jaw_L = jaw_L - cbore - thru

    # Silicone liner L (separate food-grade insert):
    liner_outer = bd.Cylinder(RI, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER)).located(
        bd.Location((center_x, 0.0, -0.5))
    )
    liner_inner = bd.Cylinder(23.6, 14.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER)).located(
        bd.Location((center_x, 0.0, -0.5))
    )
    liner_L = (liner_outer - liner_inner) & half_box

    # Mirror across XZ plane for Right finger:
    jaw_R = jaw_L.mirror(bd.Plane.XZ)
    liner_R = liner_L.mirror(bd.Plane.XZ)

    step_L = OUT_MODELS / "B601_Cup_Ring_Finger_L.step"
    step_R = OUT_MODELS / "B601_Cup_Ring_Finger_R.step"
    bd.export_step(jaw_L, str(step_L))
    bd.export_step(jaw_R, str(step_R))
    print(f"Exported STEP models: {step_L.name}, {step_R.name}")

    def to_tri(solid, tol=0.03, ang=0.1, flip=False):
        v, f = solid.tessellate(tol, ang)
        pts = np.array([[p.X, p.Y, p.Z] for p in v], dtype=np.float32) / 1000.0  # to meters
        faces = np.array(f, dtype=np.uint32)
        if flip:
            faces = faces[:, [0, 2, 1]]
        return pts, faces

    jaw_L_v, jaw_L_f = to_tri(jaw_L)
    liner_L_v, liner_L_f = to_tri(liner_L)
    jaw_R_v, jaw_R_f = to_tri(jaw_R, flip=True)
    liner_R_v, liner_R_f = to_tri(liner_R, flip=True)

    return (jaw_L_v, jaw_L_f), (liner_L_v, liner_L_f), (jaw_R_v, jaw_R_f), (liner_R_v, liner_R_f)


def build_soft_finray_step():
    """Load Seeed official Soft_Gripper_Mount.step & Soft_Gripper_Finger.step into left/right finger frames."""
    import build123d as bd

    base_dir = Path(f"{os.environ.get('REBOT_DEVARM_DIR', str(REPO.parent / 'reBot-DevArm'))}/hardware/reBot_B601_DM/3D_Printed_Parts/Soft_Gripper")
    mount_shape = bd.import_step(str(base_dir / "Soft_Gripper_Mount.step"))
    finger_shape = bd.import_step(str(base_dir / "Soft_Gripper_Finger.step"))

    vm, fm = mount_shape.tessellate(0.02, 0.1)
    vf, ff = finger_shape.tessellate(0.02, 0.1)

    vm_mm = np.array([[p.X, p.Y, p.Z] for p in vm], dtype=np.float64)
    fm_arr = np.array(fm, dtype=np.uint32)
    vf_mm = np.array([[p.X, p.Y, p.Z] for p in vf], dtype=np.float64)
    ff_arr = np.array(ff, dtype=np.uint32)

    # Align Finger into Mount frame (180 deg rotation about X -> det=+1, matching 3x M3 pin holes & 5.05 deg Z pocket)
    vf_in_mount = np.column_stack([
        vf_mm[:, 0] - 94.21288,
        -vf_mm[:, 1] + 139.47576,
        -vf_mm[:, 2],
    ])

    # Transform Mount frame -> left_finger frame (meters):
    # - Rotate -90 deg about Z: (x_lf, y_lf, z_lf) = (y_m, -x_m, z_m) -> det=+1
    # - Carriage front face at X_lf = -64.8093 mm mates flush with Mount Y_m = -15.0 mm
    # - Carriage M3 holes at Y_lf = 14.8, 24.8 mm mate with Mount X_m = +4.85, -5.15 mm
    def mount_to_left_finger_m(v_mm: np.ndarray) -> np.ndarray:
        return np.column_stack([
            (v_mm[:, 1] - 49.8093) / 1000.0,
            (-v_mm[:, 0] + 19.65) / 1000.0,
            v_mm[:, 2] / 1000.0,
        ]).astype(np.float32)

    mount_L_v = mount_to_left_finger_m(vm_mm)
    finger_L_v = mount_to_left_finger_m(vf_in_mount)

    # Mirror across XZ (Y -> -Y, flip triangle winding) for right_finger frame
    def mirror_right(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vr = v.copy()
        vr[:, 1] *= -1.0
        return vr, f[:, [0, 2, 1]].copy()

    mount_R_v, mount_R_f = mirror_right(mount_L_v, fm_arr)
    finger_R_v, finger_R_f = mirror_right(finger_L_v, ff_arr)

    return (
        (mount_L_v, fm_arr),
        (finger_L_v, ff_arr),
        (mount_R_v, mount_R_f),
        (finger_R_v, finger_R_f),
    )


# =====================================================================
# MAIN PIPELINE
# =====================================================================

def main() -> None:
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Check for worker flags
    if len(sys.argv) > 1:
        if sys.argv[1] == "--worker-cadquery":
            run_cadquery_worker(sys.argv[2])
            return
        elif sys.argv[1] == "--worker-meshopt":
            run_meshopt_worker(sys.argv[2], sys.argv[3])
            return

    import build123d as bd
    import trimesh

    print("=== Building Real Tool and Camera Meshes (rbm1) ===")

    # -----------------------------------------------------------------
    # Step A: Load CAD models and compute authentic vertex sets in METERS
    # -----------------------------------------------------------------
    parts_raw = {}

    # 1. recamera_2002w: 4 parts
    p_cover = f"{os.environ.get('RECAMERA_OSHW_DIR', str(REPO.parent / 'OSHW-reCamera-Series'))}/hardware/recamera-2002/sensors/s101-ov5647/3D_Printed_Case/recamera-sensorcover-4040-0904.stl"
    p_cooler = f"{os.environ.get('RECAMERA_OSHW_DIR', str(REPO.parent / 'OSHW-reCamera-Series'))}/hardware/recamera-2002/core/c1-2002/3D_Printed_Case/core_cooler.stl"
    p_can = f"{os.environ.get('RECAMERA_OSHW_DIR', str(REPO.parent / 'OSHW-reCamera-Series'))}/hardware/recamera-2002/base/b401-can/3D_Printed_Case/B3_CAN.stl"
    p_glass = f"{os.environ.get('RECAMERA_OSHW_DIR', str(REPO.parent / 'OSHW-reCamera-Series'))}/hardware/recamera-2002/products/gimbal/mechanical/glass-4040_6.stp"

    m_cover = trimesh.load(p_cover)
    v_cover_cam = np.column_stack([
        (-m_cover.vertices[:, 2] + 0.35) / 1000.0,
        -m_cover.vertices[:, 1] / 1000.0,
        -m_cover.vertices[:, 0] / 1000.0
    ])
    parts_raw["recamera_front_cover"] = ("recamera_2002w", v_cover_cam, m_cover.faces, [0.08, 0.09, 0.11], TOL_M)

    s_glass = bd.import_step(p_glass).solids()[0]
    v_g, f_g = s_glass.tessellate(0.05, 0.1)
    m_glass = trimesh.Trimesh([[p.X, p.Y, p.Z] for p in v_g], f_g)
    v_glass_cam = np.column_stack([
        m_glass.vertices[:, 1] / 1000.0 + 0.01805,
        -m_glass.vertices[:, 2] / 1000.0,
        -m_glass.vertices[:, 0] / 1000.0
    ])
    parts_raw["recamera_front_glass"] = ("recamera_2002w", v_glass_cam, m_glass.faces, [0.14, 0.11, 0.32], TOL_M)

    m_cooler = trimesh.load(p_cooler)
    v_cooler_cam = np.column_stack([
        m_cooler.vertices[:, 2] / 1000.0 - 0.00655,
        (m_cooler.vertices[:, 1] - 94.79397) / 1000.0,
        -(m_cooler.vertices[:, 0] - 93.34265) / 1000.0
    ])
    parts_raw["recamera_core_cooler"] = ("recamera_2002w", v_cooler_cam, m_cooler.faces, [0.66, 0.69, 0.73], TOL_M)

    m_can = trimesh.load(p_can)
    v_can_cam = np.column_stack([
        (m_can.vertices[:, 2] + 0.05) / 1000.0,
        m_can.vertices[:, 1] / 1000.0,
        -m_can.vertices[:, 0] / 1000.0
    ])
    parts_raw["recamera_rear_b3_can"] = ("recamera_2002w", v_can_cam, m_can.faces, [0.10, 0.11, 0.13], TOL_M)

    # 2. b601_recamera_mount_v8: 2 parts in end_link frame (meters)
    p_v8_body = f"{os.environ.get('REBOT_DEVARM_DIR', str(REPO.parent / 'reBot-DevArm'))}/hardware/camera-mounts/recamera-mounts/v8/reCamera_B601_Mount_v8_tilt38_body.stl"
    p_v8_top = f"{os.environ.get('REBOT_DEVARM_DIR', str(REPO.parent / 'reBot-DevArm'))}/hardware/camera-mounts/recamera-mounts/v8/reCamera_B601_Mount_v8_tilt38_top_bar.stl"

    m_v8_body = trimesh.load(p_v8_body)
    v_v8_body = ((MOUNT_R @ m_v8_body.vertices.T).T + MOUNT_P_MM) / 1000.0
    parts_raw["b601_recamera_mount_v8_body"] = ("b601_recamera_mount_v8", v_v8_body, m_v8_body.faces, [0.12, 0.14, 0.17], TOL_M)

    m_v8_top = trimesh.load(p_v8_top)
    v_v8_top = ((MOUNT_R @ m_v8_top.vertices.T).T + MOUNT_P_MM) / 1000.0
    parts_raw["b601_recamera_mount_v8_top_bar"] = ("b601_recamera_mount_v8", v_v8_top, m_v8_top.faces, [0.57, 0.78, 0.11], TOL_M)

    # 3. so101_recamera_mount: in wrist_roll_follower_so101_v1 box geom frame (meters)
    p_so101_seat = f"{os.environ.get('RECAMERA_OSHW_DIR', str(REPO.parent / 'OSHW-reCamera-Series'))}/hardware/recamera-2002/base/b401-can/arm-mounts/so-arm101/.onepiece_seat_gl.stl"
    m_so101_seat = trimesh.load(p_so101_seat)
    v_so101_seat = (m_so101_seat.vertices / 1000.0) - np.array([-0.014, -0.0002, -0.088])
    parts_raw["so101_recamera_mount_seat"] = ("so101_recamera_mount", v_so101_seat, m_so101_seat.faces, [0.57, 0.78, 0.11], TOL_M)

    # 4. Screwdriver: 9 parts in end_link frame (meters)
    p_sd_body = f"{os.environ.get('REBOT_WORKSPACE_DIR', str(REPO.parent / 'rebot-arm-workspace'))}/dist/eoat_sd_ca300l/variant_B/body.stl"
    p_sd_clamp = f"{os.environ.get('REBOT_WORKSPACE_DIR', str(REPO.parent / 'rebot-arm-workspace'))}/dist/eoat_sd_ca300l/variant_B/carriage_clamp.stl"
    p_sd_holder = f"{os.environ.get('REBOT_WORKSPACE_DIR', str(REPO.parent / 'rebot-arm-workspace'))}/dist/eoat_sd_ca300l/variant_B/guide_holder.stl"
    p_sd_sleeve = f"{os.environ.get('REBOT_WORKSPACE_DIR', str(REPO.parent / 'rebot-arm-workspace'))}/dist/eoat_sd_ca300l/variant_B/guide_sleeve_b4p15.stl"

    m_sd_body = trimesh.load(p_sd_body)
    v_sd_body = transform_link6_to_endlink(m_sd_body.vertices)
    parts_raw["sd_body"] = ("tool_screwdriver_fixed", v_sd_body, m_sd_body.faces, [0.15, 0.16, 0.18], TOL_M)

    m_sd_clamp = trimesh.load(p_sd_clamp)
    v_sd_clamp = transform_link6_to_endlink(m_sd_clamp.vertices)
    parts_raw["sd_carriage_clamp"] = ("tool_screwdriver_carriage", v_sd_clamp, m_sd_clamp.faces, [0.22, 0.24, 0.28], TOL_M)

    m_sd_holder = trimesh.load(p_sd_holder)
    v_sd_holder = transform_link6_to_endlink(m_sd_holder.vertices)
    parts_raw["sd_guide_holder"] = ("tool_screwdriver_carriage", v_sd_holder, m_sd_holder.faces, [0.18, 0.20, 0.22], TOL_M)

    m_sd_sleeve = trimesh.load(p_sd_sleeve)
    v_sd_sleeve = transform_link6_to_endlink(m_sd_sleeve.vertices)
    parts_raw["sd_guide_sleeve"] = ("tool_screwdriver_carriage", v_sd_sleeve, m_sd_sleeve.faces, [0.75, 0.78, 0.82], TOL_M)

    # Call cadquery worker for rail, springs, switch, driver housing, bit
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as cq_tmp:
        cq_tmp_path = cq_tmp.name
    try:
        subprocess.run([PYTHON_CADQUERY, str(HERE / "build_real_tool_meshes.py"), "--worker-cadquery", cq_tmp_path], check=True)
        cq_data = np.load(cq_tmp_path)

        v_rail = transform_link6_to_endlink(cq_data["rail_v"])
        parts_raw["sd_rail"] = ("tool_screwdriver_fixed", v_rail, cq_data["rail_f"], [0.85, 0.88, 0.92], TOL_M)

        v_springs = transform_link6_to_endlink(cq_data["springs_v"])
        parts_raw["sd_springs"] = ("tool_screwdriver_fixed", v_springs, cq_data["springs_f"], [0.78, 0.82, 0.86], TOL_M)

        v_switch = transform_link6_to_endlink(cq_data["switch_v"])
        parts_raw["sd_switch"] = ("tool_screwdriver_fixed", v_switch, cq_data["switch_f"], [0.18, 0.18, 0.20], TOL_M)

        v_housing = transform_link6_to_endlink(cq_data["housing_v"])
        parts_raw["sd_driver_housing"] = ("tool_screwdriver_carriage", v_housing, cq_data["housing_f"], [0.25, 0.27, 0.30], TOL_M)

        # Bit in end_link: shifted by -screwdriver_bit_origin_end_link
        tcp_bit_origin = np.array([0.05061, -0.068, 0.0])
        v_bit_end = transform_link6_to_endlink(cq_data["bit_v"])
        v_bit_centered = v_bit_end - tcp_bit_origin
        parts_raw["sd_ph1_bit"] = ("tool_screwdriver_bit", v_bit_centered, cq_data["bit_f"], [0.60, 0.64, 0.68], TOL_M)
    finally:
        if os.path.exists(cq_tmp_path):
            os.remove(cq_tmp_path)

    # 5. Suction: 6 parts in left_finger / right_finger frames
    p_suc_l = f"{os.environ.get('REBOT_WORKSPACE_DIR', str(REPO.parent / 'rebot-arm-workspace'))}/assets/suction_finger_left.stl"
    p_suc_r = f"{os.environ.get('REBOT_WORKSPACE_DIR', str(REPO.parent / 'rebot-arm-workspace'))}/assets/suction_finger_right.stl"

    m_suc_l = trimesh.load(p_suc_l)
    # Align flush with carriage front at x = -0.0648 m, centered at y = 0.018 m, z = 0.0 m
    # In suction_finger_left.stl: hole is along X at (t, 24, 16) mm; ear face is at x=27 mm
    # Map: x_finger = (x_stl - 27.0)/1000.0 - 0.040; y_finger = (y_stl - 6.0)/1000.0; z_finger = (z_stl - 16.0)/1000.0
    v_suc_l = np.column_stack([
        (m_suc_l.vertices[:, 0] - 27.0) / 1000.0 - 0.040,
        (m_suc_l.vertices[:, 1] - 6.0) / 1000.0,
        (m_suc_l.vertices[:, 2] - 16.0) / 1000.0
    ])
    parts_raw["suction_finger_left"] = ("tool_suction_left", v_suc_l, m_suc_l.faces, [0.15, 0.45, 0.75], TOL_M)

    m_suc_r = trimesh.load(p_suc_r)
    v_suc_r = np.column_stack([
        (m_suc_r.vertices[:, 0] - 27.0) / 1000.0 - 0.040,
        (m_suc_r.vertices[:, 1] + 6.0) / 1000.0,
        (m_suc_r.vertices[:, 2] - 16.0) / 1000.0
    ])
    parts_raw["suction_finger_right"] = ("tool_suction_right", v_suc_r, m_suc_r.faces, [0.18, 0.65, 0.35], TOL_M)

    hw_l, bel_l = create_suction_hardware_and_bellows(is_left=True)
    hw_r, bel_r = create_suction_hardware_and_bellows(is_left=False)

    parts_raw["suction_hardware_brass_L"] = ("tool_suction_left", hw_l.vertices, hw_l.faces, [0.83, 0.68, 0.21], TOL_M)
    parts_raw["suction_bellows_L"] = ("tool_suction_left", bel_l.vertices, bel_l.faces, [0.11, 0.31, 0.85], TOL_M)
    parts_raw["suction_hardware_brass_R"] = ("tool_suction_right", hw_r.vertices, hw_r.faces, [0.83, 0.68, 0.21], TOL_M)
    parts_raw["suction_bellows_R"] = ("tool_suction_right", bel_r.vertices, bel_r.faces, [0.11, 0.31, 0.85], TOL_M)

    # 6. Wide Cup: 4 parts (B601 Cup Ring Fingers & Liners)
    (jaw_L_v, jaw_L_f), (liner_L_v, liner_L_f), (jaw_R_v, jaw_R_f), (liner_R_v, liner_R_f) = build_cup_ring_fingers_step()

    parts_raw["cup_ring_jaw_L"] = ("tool_wide_cup_left", jaw_L_v, jaw_L_f, [0.72, 0.76, 0.80], TOL_M)
    parts_raw["cup_ring_liner_L"] = ("tool_wide_cup_left", liner_L_v, liner_L_f, [0.06, 0.46, 0.43], TOL_M)
    parts_raw["cup_ring_jaw_R"] = ("tool_wide_cup_right", jaw_R_v, jaw_R_f, [0.72, 0.76, 0.80], TOL_M)
    parts_raw["cup_ring_liner_R"] = ("tool_wide_cup_right", liner_R_v, liner_R_f, [0.06, 0.46, 0.43], TOL_M)

    # 7. Soft FinRay Gripper: 4 parts (Seeed Soft_Gripper_Mount & Soft_Gripper_Finger)
    (fm_L_v, fm_L_f), (ff_L_v, ff_L_f), (fm_R_v, fm_R_f), (ff_R_v, ff_R_f) = build_soft_finray_step()

    finray_tol = 0.00025  # 0.25 mm keeps FinRay lattice ribs crisp
    parts_raw["finray_mount_L"] = ("tool_soft_finray_left", fm_L_v, fm_L_f, [0.13, 0.15, 0.18], finray_tol)
    parts_raw["finray_finger_L"] = ("tool_soft_finray_left", ff_L_v, ff_L_f, [0.09, 0.64, 0.45], finray_tol)
    parts_raw["finray_mount_R"] = ("tool_soft_finray_right", fm_R_v, fm_R_f, [0.13, 0.15, 0.18], finray_tol)
    parts_raw["finray_finger_R"] = ("tool_soft_finray_right", ff_R_v, ff_R_f, [0.09, 0.64, 0.45], finray_tol)

    print(f"Total raw parts extracted: {len(parts_raw)}")

    # -----------------------------------------------------------------
    # Step B: Simplify via Meshoptimizer subprocess
    # -----------------------------------------------------------------
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as in_tmp, \
         tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as out_tmp:
        in_tmp_path = in_tmp.name
        out_tmp_path = out_tmp.name

    pack_in = {}
    for name, (_, v, f, _, tol) in parts_raw.items():
        pack_in[f"{name}_v"] = np.ascontiguousarray(v, dtype=np.float32)
        pack_in[f"{name}_f"] = np.ascontiguousarray(f, dtype=np.uint32)
        pack_in[f"{name}_tol"] = np.array([tol], dtype=np.float32)
    np.savez_compressed(in_tmp_path, **pack_in)

    try:
        subprocess.run([PYTHON_MESHOPT, str(HERE / "build_real_tool_meshes.py"), "--worker-meshopt", in_tmp_path, out_tmp_path], check=True)
        simp_data = np.load(out_tmp_path)
    finally:
        if os.path.exists(in_tmp_path):
            os.remove(in_tmp_path)
        if os.path.exists(out_tmp_path):
            os.remove(out_tmp_path)

    # -----------------------------------------------------------------
    # Step C: Pack binary tools.bin and generate tools_manifest.json
    # -----------------------------------------------------------------
    links: dict[str, list[dict]] = {}
    blob = bytearray()
    faces_in_total, faces_out_total = 0, 0

    print("\n--- Meshoptimizer Decimation Results ---")
    for name, (link_name, v_orig, f_orig, rgb, _) in parts_raw.items():
        v_simp = simp_data[f"{name}_v"]
        f_simp = simp_data[f"{name}_f"]

        lo, hi = v_simp.min(0), v_simp.max(0)
        span = np.where(hi > lo, hi - lo, 1.0)
        q = np.round((v_simp - lo) / span * 65535).astype("<u2")
        itype = "<u2" if len(q) <= 65536 else "<u4"

        offset = len(blob)
        blob += q.tobytes()
        blob += b"\0" * (-len(blob) % 4)
        blob += f_simp.astype(itype).tobytes()
        blob += b"\0" * (-len(blob) % 4)

        p99, dmax = deviation_mm(v_orig, f_orig, v_simp, f_simp)
        faces_in_total += len(f_orig)
        faces_out_total += len(f_simp)

        links.setdefault(link_name, []).append({
            "part": name,
            "rgb": rgb,
            "offset": offset,
            "verts": len(q),
            "faces": len(f_simp),
            "index_bytes": 2 if itype == "<u2" else 4,
            "bbox": [round(float(x), 7) for x in (*lo, *hi)],
        })
        print(f"{link_name:24s} {name:28s} {len(f_orig):6d} -> {len(f_simp):5d} faces  dev p99 {p99:.2f} max {dmax:.2f} mm")

    bin_path = OUT_MODELS / "tools.bin"
    bin_path.write_bytes(bytes(blob))

    # Top-level poses metadata
    poses = {
        "b601_cam_in_end_link": {
            "position": [-0.087498, 0.000455, 0.077239],
            "quaternion": [-0.0, 0.325568, 0.0, 0.945519]
        },
        "so101_cam_in_wrist_geom": {
            "position": [0.014, 0.054120, 0.053216],
            "quaternion": [0.627056, -0.627056, -0.326804, -0.326804]
        },
        "screwdriver_bit_origin_end_link": [0.05061, -0.068, 0.0],
        "suction_cup_tips_left": [0.0, 0.018, 0.0],
        "suction_cup_tips_right": [0.0, -0.018, 0.0]
    }

    manifest = {
        "source": "Authentic CAD models from Seeed reCamera, reBot-DevArm, and rebot-arm-workspace",
        "note": "Visual meshes simplified by meshoptimizer to rbm1 format; layout documented in decodeRbm1Part",
        "format": "rbm1",
        "file": "tools.bin",
        "bytes": len(blob),
        "links": links,
        "poses": poses,
    }

    manifest_path = OUT_MODELS / "tools_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\nTotal faces: {faces_in_total} -> {faces_out_total}")
    print(f"tools.bin: {len(blob)} raw bytes")

    # Check gzipped size
    proc = subprocess.run(f"gzip -c '{bin_path}' | wc -c", shell=True, capture_output=True, text=True, check=True)
    gz_bytes = int(proc.stdout.strip())
    print(f"tools.bin (gzipped): {gz_bytes} bytes (budget <= 160000)")

    # -----------------------------------------------------------------
    # Step D: Render Multi-View Verification PNG
    # -----------------------------------------------------------------
    print("\nRendering verification diagnostic plots (all simplified triangles, Lambertian shading)...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import scipy.spatial.transform

    fig = plt.figure(figsize=(22, 16), dpi=160)
    L = np.array([0.5, 0.5, 1.0])
    L /= np.linalg.norm(L)

    def add_shaded_mesh(ax, v, f, base_hex, alpha=0.92):
        base_rgb = np.array(matplotlib.colors.to_rgb(base_hex))
        m = trimesh.Trimesh(v, f, process=False)
        sh = 0.35 + 0.65 * np.clip(m.face_normals @ L, 0, 1)
        fc = base_rgb * sh[:, None]
        poly = Poly3DCollection(v[f], facecolors=fc, edgecolors="none", alpha=alpha)
        ax.add_collection3d(poly)

    # [a] recamera_2002w exploded and assembled
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.set_title("[a] reCamera 2002w Exploded Canonical Check (all faces, det=+1)", fontsize=11, fontweight="bold")
    layers = [
        ("CAN (-X)", simp_data["recamera_rear_b3_can_v"] - np.array([0.025, 0, 0]), simp_data["recamera_rear_b3_can_f"], "#2a303c"),
        ("Cooler", simp_data["recamera_core_cooler_v"], simp_data["recamera_core_cooler_f"], "#a0aec0"),
        ("Cover (+X)", simp_data["recamera_front_cover_v"] + np.array([0.025, 0, 0]), simp_data["recamera_front_cover_f"], "#1a202c"),
        ("Glass", simp_data["recamera_front_glass_v"] + np.array([0.035, 0, 0]), simp_data["recamera_front_glass_f"], "#702459"),
    ]
    for name, v, f, c in layers:
        add_shaded_mesh(ax1, v, f, c, alpha=0.92)
    ax1.set_xlim(-0.06, 0.06); ax1.set_ylim(-0.03, 0.03); ax1.set_zlim(-0.03, 0.03)
    ax1.set_xlabel("X (optical forward)"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z (up)")
    ax1.view_init(elev=20, azim=-55)

    # [b] v8 B601 mount + recamera_2002w + DM gripper + rotated SD-CA300L
    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    ax2.set_title("[b] B601 v8 Mount + 1:1 reCamera + Rotated SD-CA300L (end_link frame)", fontsize=11, fontweight="bold")
    b_items = [
        ("v8 body", simp_data["b601_recamera_mount_v8_body_v"], simp_data["b601_recamera_mount_v8_body_f"], "#2d3748"),
        ("v8 top bar", simp_data["b601_recamera_mount_v8_top_bar_v"], simp_data["b601_recamera_mount_v8_top_bar_f"], "#48bb78"),
        ("SD body", simp_data["sd_body_v"], simp_data["sd_body_f"], "#4a5568"),
        ("SD clamp", simp_data["sd_carriage_clamp_v"], simp_data["sd_carriage_clamp_f"], "#718096"),
        ("SD holder", simp_data["sd_guide_holder_v"], simp_data["sd_guide_holder_f"], "#4a5568"),
        ("SD sleeve", simp_data["sd_guide_sleeve_v"], simp_data["sd_guide_sleeve_f"], "#a0aec0"),
        ("SD rail", simp_data["sd_rail_v"], simp_data["sd_rail_f"], "#cbd5e0"),
        ("SD springs", simp_data["sd_springs_v"], simp_data["sd_springs_f"], "#e2e8f0"),
        ("SD switch", simp_data["sd_switch_v"], simp_data["sd_switch_f"], "#e53e3e"),
        ("SD housing", simp_data["sd_driver_housing_v"], simp_data["sd_driver_housing_f"], "#2b6cb0"),
        ("SD bit", simp_data["sd_ph1_bit_v"] + poses["screwdriver_bit_origin_end_link"], simp_data["sd_ph1_bit_f"], "#cbd5e0"),
    ]
    for name, v, f, c in b_items:
        add_shaded_mesh(ax2, v, f, c, alpha=0.88)

    # Draw reCamera unit inside B601 v8 mount
    pos_b601 = np.array(poses["b601_cam_in_end_link"]["position"])
    R_b601 = scipy.spatial.transform.Rotation.from_quat(poses["b601_cam_in_end_link"]["quaternion"]).as_matrix()
    cam_parts = [
        ("recamera_rear_b3_can", "#2a303c"),
        ("recamera_core_cooler", "#a0aec0"),
        ("recamera_front_cover", "#1a202c"),
        ("recamera_front_glass", "#702459"),
    ]
    for p_name, p_col in cam_parts:
        v_part = (R_b601 @ simp_data[f"{p_name}_v"].T).T + pos_b601
        add_shaded_mesh(ax2, v_part, simp_data[f"{p_name}_f"], p_col, alpha=0.92)

    ax2.set_xlim(-0.15, 0.08); ax2.set_ylim(-0.10, 0.05); ax2.set_zlim(-0.05, 0.12)
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)"); ax2.set_zlabel("Z (m)")
    ax2.view_init(elev=22, azim=-62)

    # [c] SO-101 wrist follower + so101_recamera_mount + recamera_2002w
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    ax3.set_title("[c] SO-101 Follower + Addon Seat + 1:1 reCamera Unit", fontsize=11, fontweight="bold")
    p_fol = REPO / "public/models/so101/wrist_roll_follower_so101_v1.stl"
    if p_fol.exists():
        m_fol = trimesh.load(p_fol)
        v_fol_geom = (m_fol.vertices) - np.array([-0.014, -0.0002, -0.088])
        add_shaded_mesh(ax3, v_fol_geom, m_fol.faces, "#e2e8f0", alpha=0.45)
    add_shaded_mesh(ax3, simp_data["so101_recamera_mount_seat_v"], simp_data["so101_recamera_mount_seat_f"], "#ed8936", alpha=0.9)

    # Draw reCamera unit inside SO-101 follower
    pos_so101 = np.array(poses["so101_cam_in_wrist_geom"]["position"])
    R_so101 = scipy.spatial.transform.Rotation.from_quat(poses["so101_cam_in_wrist_geom"]["quaternion"]).as_matrix()
    for p_name, p_col in cam_parts:
        v_part = (R_so101 @ simp_data[f"{p_name}_v"].T).T + pos_so101
        add_shaded_mesh(ax3, v_part, simp_data[f"{p_name}_f"], p_col, alpha=0.92)

    ax3.set_xlim(-0.04, 0.04); ax3.set_ylim(-0.02, 0.08); ax3.set_zlim(0.0, 0.12)
    ax3.set_xlabel("X (m)"); ax3.set_ylabel("Y (m)"); ax3.set_zlabel("Z (m)")
    ax3.view_init(elev=24, azim=-40)

    # [d] suction fingers + B601 Cup Ring Finger on DM rails
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    ax4.set_title("[d] Suction Fingers & B601 Horizontal Cup Ring (0 deg pitch)", fontsize=11, fontweight="bold")
    d_items = [
        ("Suction L", simp_data["suction_finger_left_v"], simp_data["suction_finger_left_f"], "#3182ce"),
        ("Suction R", simp_data["suction_finger_right_v"], simp_data["suction_finger_right_f"], "#38a169"),
        ("Brass L", simp_data["suction_hardware_brass_L_v"], simp_data["suction_hardware_brass_L_f"], "#d69e2e"),
        ("Bellows L", simp_data["suction_bellows_L_v"], simp_data["suction_bellows_L_f"], "#2b6cb0"),
        ("Brass R", simp_data["suction_hardware_brass_R_v"], simp_data["suction_hardware_brass_R_f"], "#d69e2e"),
        ("Bellows R", simp_data["suction_bellows_R_v"], simp_data["suction_bellows_R_f"], "#2b6cb0"),
        ("Cup Jaw L", simp_data["cup_ring_jaw_L_v"], simp_data["cup_ring_jaw_L_f"], "#a0aec0"),
        ("Cup Liner L", simp_data["cup_ring_liner_L_v"], simp_data["cup_ring_liner_L_f"], "#319795"),
        ("Cup Jaw R", simp_data["cup_ring_jaw_R_v"], simp_data["cup_ring_jaw_R_f"], "#a0aec0"),
        ("Cup Liner R", simp_data["cup_ring_liner_R_v"], simp_data["cup_ring_liner_R_f"], "#319795"),
    ]
    for name, v, f, c in d_items:
        add_shaded_mesh(ax4, v, f, c, alpha=0.88)
    ax4.set_xlim(-0.08, 0.06); ax4.set_ylim(-0.06, 0.06); ax4.set_zlim(-0.03, 0.03)
    ax4.set_xlabel("X (m)"); ax4.set_ylabel("Y (m)"); ax4.set_zlabel("Z (m)")
    ax4.view_init(elev=28, azim=-50)

    fig.tight_layout()
    diag_png = SCRATCH_DIR / "verify_cad_assemblies.png"
    fig.savefig(str(diag_png))
    plt.close(fig)
    print(f"Wrote diagnostic multi-view plot: {diag_png}")
    print("=== Tool mesh build complete ===")
    plt.close(fig)
    print(f"Wrote diagnostic multi-view plot: {diag_png}")
    print("=== Tool mesh build complete ===")


if __name__ == "__main__":
    main()
