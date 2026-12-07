"""Organic 3D banknote geometry and multi-note Kirchhoff plate gravity draping.

Pure NumPy physics (works in both standard Python and Blender's bundled Python).
Optional Blender mesh/BVH helpers run only when ``bpy`` is imported.
"""
from __future__ import annotations

import math
import numpy as np

# Official Bank of Mongolia note dimensions in millimetres (width, height).
SIZES_MM = {
    1: (115, 57),
    5: (120, 59),
    10: (125, 61),
    20: (130, 64),
    50: (135, 66),
    100: (140, 68),
    500: (145, 70),
    1000: (150, 72),
    5000: (150, 72),
    10000: (150, 72),
    20000: (150, 72),
}

CREASE_STYLES = (
    "flat_relaxed",
    "wallet_half",
    "trifold_released",
    "double_fold_released",
    "arched_curl",
    "pocket_worn",
)

PAPER_THICKNESS_M = 0.00010  # 0.10 mm cotton banknote paper gauge
STACK_CLEARANCE_M = 0.00024  # > 2x shell half-thickness + safety margin


def linen_height(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Organic low-frequency rumpled tablecloth heightfield in metres (non-periodic)."""
    p1 = (seed * 1.37) % (2 * math.pi)
    p2 = (seed * 2.71 + 0.8) % (2 * math.pi)
    p3 = (seed * 0.93 + 1.7) % (2 * math.pi)
    p4 = (seed * 1.91 + 2.4) % (2 * math.pi)
    # Broad natural cloth folds (~16-30 cm wavelength) at non-harmonic directions.
    w1 = 22.0 * x + 13.0 * y + 0.45 * np.sin(9.0 * y - 6.0 * x + p4)
    w2 = -11.0 * x + 26.0 * y + 0.35 * np.cos(7.5 * x + 11.0 * y + p1)
    return (
        0.0016 * np.sin(w1 + p1)
        + 0.0012 * np.cos(w2 + p2)
        + 0.0007 * np.sin(37.0 * x - 19.0 * y + p3)
        + 0.0004 * np.cos(51.0 * y + 29.0 * x + p4)
    )


def table_height(surface: str, x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Tabletop Z elevation in metres for a world (x, y) array."""
    if surface == "rumpled_linen":
        return linen_height(x, y, seed)
    return np.zeros_like(x, dtype=np.float64)


def _contract_arc_length(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Gently contract local X so folded ridges preserve true paper width."""
    dx = np.diff(x, axis=1)
    dz = np.diff(z, axis=1)
    # Keep total horizontal segment arc length <= original dx.
    step = dx
    # For any steep segment, solve local scale s <= 1 so hypot(s*dx, dz) <= dx,
    # clamping max slope so geometry stays well-behaved.
    safe_dz = np.clip(dz, -0.78 * step, 0.78 * step)
    new_dx = np.sqrt(np.maximum(step * step - safe_dz * safe_dz, (0.55 * step) ** 2))
    out = np.zeros_like(x)
    out[:, 1:] = np.cumsum(new_dx, axis=1)
    out -= 0.5 * out[:, -1:]
    return out


def make_rest_sheet(
    denom: int,
    style: str,
    rng: np.random.Generator,
    nx: int = 73,
    ny: int = 37,
    wear: float | None = None,
    amplitude_scale: float = 1.0,
) -> dict:
    """Build organic rest-shape geometry and per-vertex crease-wear map for a note.

    Returns local coordinates ``x, y, z_rest`` (ny x nx, metres), normalized
    ``u, v`` in [0, 1], ``crease_wear`` in [0, 1], ``softness`` in [0, 1],
    and ``wear`` scalar.
    """
    if style not in CREASE_STYLES:
        raise ValueError(f"Unknown crease style: {style}")
    width, height = (d / 1000.0 for d in SIZES_MM[denom])
    if wear is None:
        wear = float(rng.uniform(0.10, 0.85))

    u1 = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    v1 = np.linspace(0.0, 1.0, ny, dtype=np.float64)
    u, v = np.meshgrid(u1, v1)
    su = 2.0 * u - 1.0  # [-1, 1]
    sv = 2.0 * v - 1.0  # [-1, 1]

    x = (u - 0.5) * width
    y = (v - 0.5) * height

    # Real banknote edges are straight-cut paper; keep only micro edge imperfection
    # and tiny corner rounding so notes never look scalloped or fabric-like.
    edge_amp = 0.00003 + 0.00004 * wear
    tip_round = 0.00018 + 0.00022 * wear
    p_e1, p_e2 = rng.uniform(0, 2 * math.pi, size=2)
    x = x + (su ** 11) * (edge_amp * np.sin(10.0 * sv + p_e1) - tip_round * (sv ** 18))
    y = y + (sv ** 11) * (edge_amp * np.sin(16.0 * su + sv + p_e2) - 0.65 * tip_round * (su ** 18))

    z_rest = np.zeros_like(x)
    crease_energy = np.zeros_like(x)

    def add_crease(u0: float, tilt: float, amp_mm: float, sigma_u: float, sign: float = 1.0):
        nonlocal z_rest, crease_energy
        d = (u - u0) + tilt * (v - 0.5)
        # Smooth tent-like ridge with rounded crest (authentic cotton crease).
        ridge = np.exp(-np.sqrt((d / sigma_u) ** 2 + 0.12) + math.sqrt(0.12))
        # Subtle variation along the vertical axis so creases aren't robotic extrusions.
        along = 1.0 + rng.uniform(-0.18, 0.18) * (v - 0.5)
        z_rest += sign * (amp_mm / 1000.0) * amplitude_scale * ridge * along
        crease_energy += np.clip(amp_mm / 8.0, 0.2, 1.3) * np.exp(-((d / max(sigma_u * 0.35, 0.014)) ** 2))

    if style == "flat_relaxed":
        softness = float(rng.uniform(0.18, 0.45))
        bow = rng.uniform(-1.6, 2.4) * amplitude_scale / 1000.0
        z_rest += bow * (su ** 2) * (0.7 + 0.3 * sv)
        # Faint residual wallet impression
        if rng.random() < 0.65:
            add_crease(rng.uniform(0.46, 0.54), rng.uniform(-0.04, 0.04),
                       rng.uniform(0.8, 2.2), rng.uniform(0.09, 0.15), rng.choice([-1.0, 1.0]))
    elif style == "wallet_half":
        softness = float(rng.uniform(0.20, 0.55))
        sign = float(rng.choice([1.0, 1.0, -1.0]))
        u0 = float(rng.uniform(0.44, 0.56))
        tilt = float(rng.uniform(-0.07, 0.07))
        add_crease(u0, tilt, rng.uniform(4.0, 10.5), rng.uniform(0.08, 0.15), sign)
        # Subtle lifted corner recoil
        c_sign = float(rng.choice([-1.0, 1.0]))
        z_rest += (rng.uniform(0.8, 2.4) / 1000.0) * amplitude_scale * (np.clip(c_sign * su, 0, 1) ** 3) * (sv ** 2)
    elif style == "trifold_released":
        softness = float(rng.uniform(0.22, 0.58))
        s1 = float(rng.choice([1.0, -1.0]))
        s2 = float(rng.choice([1.0, -1.0]))
        add_crease(rng.uniform(0.30, 0.37), rng.uniform(-0.05, 0.05), rng.uniform(3.0, 8.0), rng.uniform(0.06, 0.11), s1)
        add_crease(rng.uniform(0.63, 0.70), rng.uniform(-0.05, 0.05), rng.uniform(2.5, 7.5), rng.uniform(0.06, 0.11), s2)
    elif style == "double_fold_released":
        softness = float(rng.uniform(0.22, 0.60))
        flip = float(rng.choice([1.0, -1.0]))
        add_crease(rng.uniform(0.22, 0.28), rng.uniform(-0.04, 0.04), rng.uniform(2.5, 6.5), rng.uniform(0.05, 0.09), flip)
        add_crease(rng.uniform(0.47, 0.53), rng.uniform(-0.04, 0.04), rng.uniform(4.0, 9.5), rng.uniform(0.06, 0.11), -flip)
        add_crease(rng.uniform(0.72, 0.78), rng.uniform(-0.04, 0.04), rng.uniform(2.0, 5.5), rng.uniform(0.05, 0.09), flip)
    elif style == "arched_curl":
        softness = float(rng.uniform(0.15, 0.42))
        arch = rng.uniform(2.8, 8.0) * amplitude_scale / 1000.0
        diag = rng.uniform(-0.6, 0.6)
        phase_u = su + diag * 0.45 * sv
        if rng.random() < 0.5:
            z_rest += arch * (0.5 * (phase_u ** 2))
        else:
            z_rest += arch * (1.0 - 0.5 * (phase_u ** 2))
        if rng.random() < 0.6:
            add_crease(rng.uniform(0.45, 0.55), rng.uniform(-0.06, 0.06), rng.uniform(1.5, 4.0), 0.12, 1.0)
    else:  # pocket_worn
        softness = float(rng.uniform(0.45, 0.85))
        wear = max(wear, float(rng.uniform(0.45, 0.90)))
        add_crease(rng.uniform(0.45, 0.55), rng.uniform(-0.10, 0.10), rng.uniform(2.8, 7.5), rng.uniform(0.07, 0.13),
                   float(rng.choice([1.0, -1.0])))
        # Diagonal secondary crease + dog-eared corner
        corner_u = float(rng.choice([-1.0, 1.0]))
        corner_v = float(rng.choice([-1.0, 1.0]))
        dc = (corner_u * su + 0.7 * corner_v * sv - 1.05)
        z_rest += (rng.uniform(2.0, 5.0) / 1000.0) * amplitude_scale * np.clip(dc, 0, None) ** 1.4
        crease_energy += 0.7 * np.exp(-((dc / 0.18) ** 2)) * (dc > -0.3)

    # Multi-frequency organic paper waviness (present on all real handled notes).
    p_w = rng.uniform(0, 2 * math.pi, size=4)
    w_amp = (0.00025 + 0.00055 * wear) * amplitude_scale
    z_rest += w_amp * (
        0.55 * np.sin(2.0 * math.pi * (1.3 * u + 0.4 * v) + p_w[0])
        + 0.30 * np.cos(2.0 * math.pi * (2.6 * u - 1.1 * v) + p_w[1])
        + 0.15 * np.sin(2.0 * math.pi * (4.1 * u + 2.2 * v) + p_w[2])
    )
    z_rest -= float(z_rest.min())

    # Contract X gently to prevent unnatural texture stretching on creases.
    x = _contract_arc_length(x, z_rest)

    # Edge handling wear + crease line wear (0..1) for subtle Cycles shader modulation.
    edge_dist = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    edge_wear = np.exp(-edge_dist / 0.045) * 0.45
    crease_wear = np.clip((crease_energy * 0.75 + edge_wear) * wear, 0.0, 1.0)

    return {
        "denom": denom,
        "width": width,
        "height": height,
        "nx": nx,
        "ny": ny,
        "u": u,
        "v": v,
        "x": x,
        "y": y,
        "z_rest": z_rest,
        "crease_wear": crease_wear,
        "softness": softness,
        "wear": wear,
        "style": style,
    }


def settle_plate(
    floor: np.ndarray,
    rest: np.ndarray,
    pitch: float,
    softness: float,
    iters: int = 750,
    max_lift_m: float = 0.016,
) -> tuple[np.ndarray, float]:
    """Static small-slope Kirchhoff plate under gravity constrained above ``floor``.

    Uses Nesterov-accelerated projected gradient descent (same physical model
    as ``generate/paper_study.py``, tuned for fast multi-note convergence).
    """
    rigidity = 0.00055 * (0.0008 ** softness)  # illustrative bending rigidity, N m
    load = 0.090 * 9.81 * (pitch ** 4) / rigidity
    # Initialize at floor + clamped rest departure so creases settle from near-equilibrium.
    z = np.maximum(floor, floor + np.minimum(rest - rest.min(), max_lift_m) * 0.5)
    ahead = z.copy()
    step = 1.0 / 64.0
    for i in range(iters):
        d = ahead - rest
        xx = np.diff(d, n=2, axis=1)
        yy = np.diff(d, n=2, axis=0)
        xy = 2.0 * np.diff(np.diff(d, axis=0), axis=1)
        grad = np.full_like(d, load)
        grad[:, :-2] += xx
        grad[:, 1:-1] -= 2.0 * xx
        grad[:, 2:] += xx
        grad[:-2] += yy
        grad[1:-1] -= 2.0 * yy
        grad[2:] += yy
        grad[:-1, :-1] += xy
        grad[1:, 1:] += xy
        grad[1:, :-1] -= xy
        grad[:-1, 1:] -= xy
        new = np.maximum(floor, ahead - grad * step)
        ahead = new + (i / (i + 3.0)) * (new - z)
        z = new
    return z, float(rigidity)


def _sample_settled_sheet(sheet: dict, wx: np.ndarray, wy: np.ndarray, pad: float = 0.0012) -> np.ndarray:
    """Bilinearly interpolate a settled lower sheet's Z height at world (wx, wy).

    Returns ``-inf`` outside the lower sheet's footprint (expanded by ``pad``
    for smooth bridging over cut paper edges).
    """
    cx, cy, yaw = sheet["cx"], sheet["cy"], sheet["yaw"]
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx = wx - cx
    dy = wy - cy
    lx = c * dx - s * dy
    ly = s * dx + c * dy

    # Actual contracted local extent
    x_min = float(sheet["x"][:, 0].min())
    x_max = float(sheet["x"][:, -1].max())
    y_min = float(sheet["y"][0, :].min())
    y_max = float(sheet["y"][-1, :].max())

    inside = (
        (lx >= x_min - pad)
        & (lx <= x_max + pad)
        & (ly >= y_min - pad)
        & (ly <= y_max + pad)
    )
    out = np.full_like(wx, -1e9, dtype=np.float64)
    if not np.any(inside):
        return out

    ny, nx = sheet["z"].shape
    fu = np.clip((lx[inside] - x_min) / max(x_max - x_min, 1e-6), 0.0, 1.0) * (nx - 1)
    fv = np.clip((ly[inside] - y_min) / max(y_max - y_min, 1e-6), 0.0, 1.0) * (ny - 1)
    i0 = np.floor(fu).astype(np.int32)
    j0 = np.floor(fv).astype(np.int32)
    i1 = np.minimum(i0 + 1, nx - 1)
    j1 = np.minimum(j0 + 1, ny - 1)
    tu = fu - i0
    tv = fv - j0

    z = sheet["z"]
    z_interp = (
        (1.0 - tu) * (1.0 - tv) * z[j0, i0]
        + tu * (1.0 - tv) * z[j0, i1]
        + (1.0 - tu) * tv * z[j1, i0]
        + tu * tv * z[j1, i1]
    )
    out[inside] = z_interp
    return out


def settle_note_on_pile(
    sheet: dict,
    cx: float,
    cy: float,
    yaw: float,
    surface: str,
    surface_seed: int,
    lower_sheets: list[dict],
    extra_obstacles: list[dict] | None = None,
    iters: int = 750,
) -> dict:
    """Place a note at world (cx, cy, yaw) and drape it physically over lower notes."""
    c, s = math.cos(yaw), math.sin(yaw)
    wx = cx + c * sheet["x"] - s * sheet["y"]
    wy = cy + s * sheet["x"] + c * sheet["y"]

    floor = table_height(surface, wx, wy, surface_seed) + 0.00018
    for lower in lower_sheets:
        z_low = _sample_settled_sheet(lower, wx, wy)
        floor = np.maximum(floor, z_low + STACK_CLEARANCE_M)
    if extra_obstacles:
        for obs in extra_obstacles:
            z_obs = _sample_settled_sheet(obs, wx, wy)
            floor = np.maximum(floor, z_obs + obs.get("clearance", STACK_CLEARANCE_M))

    pitch = sheet["width"] / (sheet["nx"] - 1)
    z, rigidity = settle_plate(floor, sheet["z_rest"], pitch, sheet["softness"], iters=iters)

    settled = dict(sheet)
    settled.update(
        cx=float(cx),
        cy=float(cy),
        yaw=float(yaw),
        wx=wx,
        wy=wy,
        z=z,
        floor=floor,
        rigidity_Nm=rigidity,
        mean_bridge_gap_mm=float((z - floor).mean() * 1000.0),
        max_bridge_gap_mm=float((z - floor).max() * 1000.0),
    )
    return settled


def make_receipt_or_card_sheet(
    width_m: float,
    height_m: float,
    cx: float,
    cy: float,
    yaw: float,
    surface: str,
    surface_seed: int,
    lower_sheets: list[dict],
    kind: str,
    rng: np.random.Generator,
) -> dict:
    """Create a physically draped 3D thermal receipt or rigid plastic card mesh."""
    is_card = kind == "card"
    if is_card:
        # Flat rigid PVC card with clean stadium/rounded perimeter (built via ngon+bevel in Blender).
        nx, ny = 9, 7
        u1 = np.linspace(0.0, 1.0, nx, dtype=np.float64)
        v1 = np.linspace(0.0, 1.0, ny, dtype=np.float64)
        u, v = np.meshgrid(u1, v1)
        x = (u - 0.5) * width_m
        y = (v - 0.5) * height_m
        c, s = math.cos(yaw), math.sin(yaw)
        wx = cx + c * x - s * y
        wy = cy + s * x + c * y
        floor = table_height(surface, wx, wy, surface_seed) + 0.00042
        for lower in lower_sheets:
            z_low = _sample_settled_sheet(lower, wx, wy)
            floor = np.maximum(floor, z_low + 0.00050)
        z = np.full_like(x, float(floor.max()))
        clearance = 0.00085
    else:
        nx, ny = 41, 29
        u1 = np.linspace(0.0, 1.0, nx, dtype=np.float64)
        v1 = np.linspace(0.0, 1.0, ny, dtype=np.float64)
        u, v = np.meshgrid(u1, v1)
        x = (u - 0.5) * width_m
        y = (v - 0.5) * height_m
        # Thermal receipt paper: thin, slight curl along feed direction + gentle fold.
        sv = 2.0 * v - 1.0
        su = 2.0 * u - 1.0
        curl = rng.uniform(0.0012, 0.0045)
        z_rest = curl * (sv ** 2) + rng.uniform(0.0005, 0.0022) * np.exp(-((sv / 0.22) ** 2))
        z_rest += 0.0003 * np.sin(5.0 * su + rng.uniform(0, 6.28))
        z_rest -= float(z_rest.min())
        c, s = math.cos(yaw), math.sin(yaw)
        wx = cx + c * x - s * y
        wy = cy + s * x + c * y
        floor = table_height(surface, wx, wy, surface_seed) + 0.00016
        for lower in lower_sheets:
            z_low = _sample_settled_sheet(lower, wx, wy)
            floor = np.maximum(floor, z_low + STACK_CLEARANCE_M)
        pitch = width_m / (nx - 1)
        z, _ = settle_plate(floor, z_rest, pitch, softness=0.55, iters=500)
        clearance = STACK_CLEARANCE_M

    return {
        "kind": kind,
        "width": width_m,
        "height": height_m,
        "nx": nx,
        "ny": ny,
        "u": u,
        "v": v,
        "x": x,
        "y": y,
        "wx": wx,
        "wy": wy,
        "z": z,
        "cx": float(cx),
        "cy": float(cy),
        "yaw": float(yaw),
        "clearance": clearance,
    }


def build_blender_card(name: str, sheet: dict, supports_bvh: list | None = None):
    """Build a crisp flat rounded-corner PVC card mesh with zero corner shading pinching."""
    import bpy
    from mathutils.bvhtree import BVHTree

    w, h = sheet["width"], sheet["height"]
    r = 0.0032
    arc_n = 6
    pts_local = []
    # Counter-clockwise perimeter around the four rounded corners.
    corners_arc = [
        (w / 2 - r, -h / 2 + r, -math.pi / 2, 0.0),
        (w / 2 - r, h / 2 - r, 0.0, math.pi / 2),
        (-w / 2 + r, h / 2 - r, math.pi / 2, math.pi),
        (-w / 2 + r, -h / 2 + r, math.pi, 1.5 * math.pi),
    ]
    for acx, acy, a0, a1 in corners_arc:
        for k in range(arc_n + 1):
            ang = a0 + (a1 - a0) * (k / arc_n)
            pts_local.append((acx + r * math.cos(ang), acy + r * math.sin(ang)))

    c, s = math.cos(sheet["yaw"]), math.sin(sheet["yaw"])
    z0 = float(sheet["z"].max())
    verts = [(sheet["cx"] + c * lx - s * ly, sheet["cy"] + s * lx + c * ly, z0) for lx, ly in pts_local]
    n = len(verts)
    verts.append((sheet["cx"], sheet["cy"], z0))  # center fan vertex for clean flat triangulation
    faces = [(n, i, (i + 1) % n) for i in range(n)]

    dz = 0.0
    if supports_bvh is not None:
        v_arr = np.asarray(verts, dtype=np.float64)
        for _ in range(40):
            sh = v_arr.copy()
            sh[:, 2] += dz
            tree = BVHTree.FromPolygons(sh.tolist(), faces)
            if not any(tree.overlap(low) for low in supports_bvh):
                break
            dz += 0.00020
        v_arr[:, 2] += dz
        verts = v_arr.tolist()
        up = v_arr.copy()
        up[:, 2] += 0.00076
        supports_bvh.append(BVHTree.FromPolygons(up.tolist(), faces))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    # Flat shading keeps the rigid plastic top completely mirror-smooth!
    uv = mesh.uv_layers.new(name="FrontUV")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            lx, ly = (0.0, 0.0) if vi == n else pts_local[vi]
            uv.uv[li].vector = (lx / w + 0.5, ly / h + 0.5)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, dz


def build_blender_sheet(name: str, sheet: dict, supports_bvh: list | None = None, shell_thickness: float = PAPER_THICKNESS_M):
    """Create a Blender mesh object from a settled sheet and verify zero BVH overlap."""
    import bpy
    from mathutils.bvhtree import BVHTree

    ny, nx = sheet["z"].shape
    verts = np.stack((sheet["wx"], sheet["wy"], sheet["z"]), axis=-1).reshape(-1, 3)
    ids = np.arange(ny * nx, dtype=np.int32).reshape(ny, nx)
    faces = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(-1, 4)

    # Exact triangle-to-triangle separation check against all lower meshes.
    dz = 0.0
    if supports_bvh is not None:
        tris = []
        for a, b, c, d in faces:
            tris.append((int(a), int(b), int(c)))
            tris.append((int(a), int(c), int(d)))
        for _ in range(40):
            shifted = verts.copy()
            shifted[:, 2] += dz
            tree = BVHTree.FromPolygons(shifted.tolist(), tris)
            if not any(tree.overlap(low) for low in supports_bvh):
                break
            dz += 0.00018
        verts[:, 2] += dz
        # Recompute tree including shell thickness margin so upper sheets stay clear.
        upper_verts = verts.copy()
        upper_verts[:, 2] += shell_thickness
        supports_bvh.append(BVHTree.FromPolygons(upper_verts.tolist(), tris))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    mesh.shade_smooth()

    # Primary UV (front) and horizontally mirrored Reverse UV (back).
    uv = mesh.uv_layers.new(name="FrontUV")
    rev = mesh.uv_layers.new(name="BackUV")
    loops = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    u_loop = (loops % nx) / (nx - 1)
    v_loop = (loops // nx) / (ny - 1)
    uv.uv.foreach_set("vector", np.column_stack((u_loop, v_loop)).astype("f").ravel())
    rev.uv.foreach_set("vector", np.column_stack((1.0 - u_loop, v_loop)).astype("f").ravel())

    if "crease_wear" in sheet:
        attr = mesh.attributes.new(name="crease_wear", type="FLOAT", domain="POINT")
        attr.data.foreach_set("value", sheet["crease_wear"].astype("f").ravel())

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    # Corner vertex indices clockwise from top-left of the visible face:
    # top-left (v=1, u=0), top-right (v=1, u=1), bottom-right (v=0, u=1), bottom-left (v=0, u=0)
    corners = ((ny - 1) * nx, ny * nx - 1, nx - 1, 0)
    return obj, corners, dz
