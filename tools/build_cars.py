"""Procedural Blender -> glTF-Binary car factory for racing_engine.

Builds stylized PBR cars using the exact 5-node layout expected by src/asset.rs:
  CHASSIS, WHEEL_FL, WHEEL_FR, WHEEL_RL, WHEEL_RR
Wheel node translations are axle centers in glTF Y-up space (+X forward, +Y up,
+Z right), and wheel meshes are centered on the axle with min_y = -radius.

Blender axes: +X forward, +Y left, +Z up; export_yup=True maps to glTF Y-up.

Usage:
  blender -b -P tools/build_cars.py -- muscle [output.glb]
  blender -b -P tools/build_cars.py -- all
"""

import bpy
import bmesh
import math
import os
import sys
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VEHICLES = os.path.join(ROOT, "vehicles")
PI = math.pi


# --------------------------------------------------------------------------- primitives
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, color, metallic=0.0, roughness=0.5, emission=None, emission_strength=1.0,
             coat=0.0, coat_roughness=0.08):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    # Real automotive clear coat; exported as KHR_materials_clearcoat.
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return m


def _finish(obj, mat, bevel=0.0, smooth_angle=35.0):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.limit_method = "ANGLE"
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    if smooth_angle is not None:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_angle))
    return obj


def box(name, size, loc, mat, bevel=0.015, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return _finish(o, mat, bevel)


def cyl(name, radius, depth, loc, mat, axis="Z", verts=32, bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    o = bpy.context.active_object
    o.name = name
    if axis == "Y":
        o.rotation_euler = (PI / 2, 0.0, 0.0)
    elif axis == "X":
        o.rotation_euler = (0.0, PI / 2, 0.0)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finish(o, mat, bevel)


def loft(name, sections, mat, smooth_angle=38.0):
    """Loft a closed body shell from cross-sections: [(x, [(y, z), ...]), ...]."""
    n = len(sections[0][1])
    mesh = bpy.data.meshes.new(name + "_Mesh")
    verts = []
    for x, ring in sections:
        assert len(ring) == n
        for y, z in ring:
            verts.append((x, y, z))
    faces = []
    for s in range(len(sections) - 1):
        a, b = s * n, (s + 1) * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((a + j, a + k, b + k, b + j))
    faces.append(tuple(reversed(range(n))))
    faces.append(tuple(range((len(sections) - 1) * n, len(sections) * n)))
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return _finish(obj, mat, bevel=0.0, smooth_angle=smooth_angle)


def ring(half_w, z_bot, z_top, shoulder=0.82, taper=0.0):
    """8-point symmetric cross-section in (y, z), CCW viewed from +X."""
    w = half_w - taper
    wt = half_w * shoulder - taper
    return [
        (0.0, z_bot),
        (w * 0.88, z_bot),
        (w, z_bot + (z_top - z_bot) * 0.28),
        (wt, z_top),
        (-wt, z_top),
        (-w, z_bot + (z_top - z_bot) * 0.28),
        (-w * 0.88, z_bot),
    ]


def cut_wheel_arches(body, anchors, clearance=0.055):
    """Boolean out cylindrical wheel wells along the axle (Y) direction."""
    seen = set()
    for (x, _y, z), r in anchors:
        key = (round(x, 3), round(r, 3))
        if key in seen:
            continue
        seen.add(key)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r + clearance, depth=2.8,
                                            location=(x, 0.0, z), rotation=(PI / 2, 0.0, 0.0))
        cutter = bpy.context.active_object
        cutter.name = "ArchCutter"
        bpy.context.view_layer.objects.active = body
        mod = body.modifiers.new("WheelArch", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)
    return body


def arch_lip(name, anchor, radius, side_y, mat):
    """Thin arch trim around a wheel opening."""
    bpy.ops.mesh.primitive_torus_add(major_segments=28, minor_segments=8,
                                     major_radius=radius + 0.07, minor_radius=0.028,
                                     location=(anchor[0], side_y, anchor[2]),
                                     rotation=(PI / 2, 0.0, 0.0))
    o = bpy.context.active_object
    o.name = name
    return _finish(o, mat, bevel=0.0, smooth_angle=45.0)


def torus(name, major_radius, minor_radius, loc, mat, scale=(1.0, 1.0, 1.0), rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_torus_add(major_segments=40, minor_segments=10,
                                     major_radius=major_radius, minor_radius=minor_radius,
                                     location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return _finish(o, mat, bevel=0.0, smooth_angle=45.0)


def rod(name, p1, p2, radius, mat):
    """Cylinder between two points (suspension wishbones, wing pylons, halo struts)."""
    a, b = Vector(p1), Vector(p2)
    mid = (a + b) * 0.5
    length = (b - a).length
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=radius, depth=length, location=mid)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference((b - a).normalized())
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finish(o, mat, bevel=0.0, smooth_angle=30.0)


def seam_loop(prefix, points, radius, mat):
    """Closed dark panel-gap loop in 3D (door shut lines, decklid outlines)."""
    parts = []
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        parts.append(rod(f"{prefix}_Seam{i}", a, b, radius, mat))
    return parts


def slat_row(prefix, start, count, spacing, size, mat, axis="z", rot=(0.0, 0.0, 0.0)):
    """Repeated thin vent/grille slats offset along X or Z."""
    parts = []
    for i in range(count):
        loc = list(start)
        loc[0 if axis == "x" else 2] += spacing * i
        parts.append(box(f"{prefix}_Slat{i}", size, tuple(loc), mat, bevel=0.004, rot=rot))
    return parts


def fastener_row(prefix, positions, mat, radius=0.018):
    """Small side-facing fasteners/bolts (axis along Y)."""
    return [cyl(f"{prefix}_Bolt{i}", radius, 0.028, pos, mat, axis="Y", verts=12)
            for i, pos in enumerate(positions)]


def add_road_car_details(prefix, chassis, anchors, seam_mat, bright_mat, *,
                         side_y, door_x, sill_z, shoulder_z,
                         hood_front, hood_rear, hood_z_front, hood_z_rear,
                         grille_x, grille_z, light_z,
                         fuel_x=None, antenna_x=None, antenna_z=1.45,
                         rear_door_x=None):
    """Hard-surface detailing shared by the road cars: shut lines, handles,
    hood/deck seams, pins, grille slats, projector lamps, fuel cap, antenna."""
    for side in (-1.0, 1.0):
        y = side * side_y
        # Door shut line(s)
        door_xs = [door_x[0], door_x[1]]
        if rear_door_x is not None:
            door_xs = [door_x[0], door_x[1], rear_door_x]
        for dx in door_xs:
            chassis.append(rod(f"{prefix}_DoorSeam_{side}_{dx}", (dx, y, sill_z), (dx, y, shoulder_z),
                               0.008, seam_mat))
        chassis.append(rod(f"{prefix}_DoorTop_{side}", (door_xs[0], y, shoulder_z),
                           (door_xs[-1], y, shoulder_z), 0.008, seam_mat))
        # Handles centered on each door.
        handle_xs = [door_x[0] - 0.28]
        if rear_door_x is not None:
            handle_xs.append((door_x[1] + rear_door_x) * 0.5)
        for hx in handle_xs:
            chassis.append(box(f"{prefix}_Handle_{side}_{hx}", (0.17, 0.045, 0.035),
                               (hx, y + side * 0.012, shoulder_z - 0.09), bright_mat, bevel=0.008))
        # Hood and decklid shut lines following the top surface.
        for hy in (-0.60, 0.60):
            chassis.append(rod(f"{prefix}_HoodSeam_{side}_{hy}",
                               (hood_front, hy, hood_z_front), (hood_rear, hy, hood_z_rear),
                               0.007, seam_mat))
        # Hood pins.
        for px, pz in ((hood_front + 0.12, hood_z_front), (hood_rear - 0.08, hood_z_rear)):
            chassis.append(cyl(f"{prefix}_HoodPin_{side}_{px}", 0.022, 0.025,
                               (px, side * 0.52, pz + 0.012), bright_mat, axis="Z", verts=10))
        if fuel_x is not None:
            chassis.append(cyl(f"{prefix}_FuelCap_{side}", 0.055, 0.025,
                               (fuel_x, y + side * 0.006, shoulder_z - 0.04), bright_mat,
                               axis="Y", verts=20))
    # Grille slats and projector lamp internals.
    chassis.extend(slat_row(f"{prefix}_Grille", (grille_x, 0.0, grille_z - 0.07), 4, 0.055,
                            (0.035, 0.92, 0.022), seam_mat, axis="z"))
    for li, ly in enumerate((-0.52, -0.20, 0.20, 0.52)):
        chassis.append(cyl(f"{prefix}_Projector{li}", 0.045, 0.045,
                           (grille_x + 0.03, ly, light_z), bright_mat, axis="X", verts=16))
    # Shark-fin antenna.
    if antenna_x is not None:
        chassis.append(box(f"{prefix}_Antenna", (0.22, 0.025, 0.12), (antenna_x, 0.0, antenna_z),
                           seam_mat, bevel=0.008))
    return chassis


def make_wheel(prefix, anchor, radius, width, mats, spokes=5, style="mag"):
    """Return wheel parts centered on the axle (local origin), axis along Blender Y."""
    parts = []
    tire, rim, disc, caliper, accent = mats
    parts.append(cyl(prefix + "_Tire", radius, width, (0, 0, 0), tire, axis="Y", verts=40, bevel=0.035))
    # Recessed barrel + bright outer lip so spokes remain visible.
    parts.append(cyl(prefix + "_Barrel", radius * 0.65, width * 0.72, (0, 0, 0), tire, axis="Y", verts=32))
    for face in (-1.0, 1.0):
        bpy.ops.mesh.primitive_torus_add(major_segments=28, minor_segments=8,
                                         major_radius=radius * 0.64, minor_radius=0.022,
                                         location=(0.0, face * width * 0.44, 0.0),
                                         rotation=(PI / 2, 0.0, 0.0))
        lip = bpy.context.active_object
        lip.name = f"{prefix}_Lip_{face}"
        parts.append(_finish(lip, rim, bevel=0.0, smooth_angle=45.0))
    parts.append(cyl(prefix + "_Hub", radius * 0.15, width * 1.04, (0, 0, 0), accent, axis="Y", verts=20))
    # Spokes on both faces in the XZ plane, rotated around the axle (Y).
    for face in (-1.0, 1.0):
        for s in range(spokes):
            ang = 2.0 * PI * s / spokes
            r_mid = radius * 0.36
            sx = math.cos(ang) * r_mid
            sz = math.sin(ang) * r_mid
            spoke_w = radius * (0.13 if style == "mag" else 0.08)
            parts.append(
                box(
                    f"{prefix}_Spoke{face}_{s}",
                    (radius * 0.50, width * 0.10, spoke_w),
                    (sx, face * width * 0.45, sz),
                    rim,
                    bevel=0.005,
                    rot=(0.0, -ang, 0.0),
                )
            )
    # Lug nuts on both faces.
    for face in (-1.0, 1.0):
        for s in range(5):
            ang = 2.0 * PI * s / 5.0 + 0.31
            parts.append(cyl(f"{prefix}_Lug{face}_{s}", radius * 0.045, width * 0.10,
                             (math.cos(ang) * radius * 0.24, face * width * 0.50,
                              math.sin(ang) * radius * 0.24), accent, axis="Y", verts=10))
    # Brake rotor and caliper offset slightly inboard toward the car center.
    side = 1.0 if anchor[1] > 0 else -1.0
    parts.append(cyl(prefix + "_Disc", radius * 0.56, 0.022, (0, -side * width * 0.18, 0), disc, axis="Y", verts=28))
    parts.append(
        box(prefix + "_Caliper", (0.09, 0.07, 0.16),
            (radius * 0.40, -side * width * 0.20, radius * 0.12), caliper, bevel=0.008)
    )
    return parts


# --------------------------------------------------------------------------- export
def join_objects(objs, name):
    objs = [o for o in objs if o and o.name in bpy.data.objects and o.type == "MESH"]
    assert objs, f"no meshes to join for {name}"
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    out.name = name
    out.data.name = name + "_Mesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if not out.data.uv_layers:
        out.data.uv_layers.new(name="UVMap")
    return out


def export_car(name, chassis_parts, wheel_specs, out_path):
    """wheel_specs: {node_name: (anchor_blender, parts)}"""
    chassis = join_objects(chassis_parts, "CHASSIS")
    keep = {chassis}
    for wname, (anchor, parts) in wheel_specs.items():
        wobj = join_objects(parts, wname)
        wobj.location = anchor
        keep.add(wobj)
    bpy.context.view_layer.update()

    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in keep:
        o.select_set(True)
    bpy.context.view_layer.objects.active = chassis

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_materials="EXPORT",
        export_normals=True,
        export_texcoords=True,
        export_cameras=False,
        export_lights=False,
        use_selection=True,
    )
    for node in [chassis] + [w[1] for w in []]:
        pass
    print("EXPORT", name, out_path, os.path.getsize(out_path), "bytes")
    print("  CHASSIS verts", len(chassis.data.vertices), "mats", len(chassis.data.materials))
    for wname, (anchor, _) in wheel_specs.items():
        obj = bpy.data.objects[wname]
        ys = [v.co.z for v in obj.data.vertices]
        print(" ", wname, "anchor", tuple(round(c, 3) for c in anchor),
              "radius", round(-min(ys), 3), "verts", len(obj.data.vertices))


def preview(car_name, out_png):
    """Render a 3/4 preview of the assembled car with EEVEE (best effort)."""
    bpy.ops.object.camera_add(location=(6.2, -5.6, 3.0))
    cam = bpy.context.active_object
    direction = Vector((0.0, 0.0, 0.60)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    bpy.ops.object.light_add(type="SUN", location=(4.0, -3.0, 8.0))
    sun = bpy.context.active_object
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(35), math.radians(20), math.radians(25))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 500
    scene.render.resolution_percentage = 100
    scene.render.filepath = out_png
    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.04, 0.06, 0.10, 1.0)
    bpy.ops.render.render(write_still=True)
    print("PREVIEW", out_png)


# --------------------------------------------------------------------------- muscle car
# =========================================================================== car_kit
# Hard-surface helpers used by the upgraded car builders (kit v2).

def _mk_obj(name, verts, faces, mats, smooth_angle=45.0):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for m in (mats if isinstance(mats, (list, tuple)) else [mats]):
        mesh.materials.append(m)
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    if smooth_angle is not None:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_angle))
    return obj


def lathe(name, profile, mat, segments=64, loc=(0.0, 0.0, 0.0), axis="Y", smooth_angle=40.0):
    """Revolve a closed (radius, axial) polygon around an axis through loc."""
    n = len(profile)
    verts = []
    for s in range(segments):
        a = 2.0 * PI * s / segments
        ca, sa = math.cos(a), math.sin(a)
        for r, axial in profile:
            if axis == "Y":
                verts.append((r * ca + loc[0], axial + loc[1], r * sa + loc[2]))
            elif axis == "Z":
                verts.append((r * ca + loc[0], r * sa + loc[1], axial + loc[2]))
            else:
                verts.append((axial + loc[0], r * ca + loc[1], r * sa + loc[2]))
    faces = []
    for s in range(segments):
        t = (s + 1) % segments
        for j in range(n):
            k = (j + 1) % n
            faces.append((s * n + j, s * n + k, t * n + k, t * n + j))
    return _mk_obj(name, verts, faces, mat, smooth_angle)


def sweep_profile(name, pts, profile, mat, up_hint=(0.0, 0.0, 1.0), smooth_angle=42.0, closed=False, caps=True):
    """Sweep a closed 2D profile (u = sideways, v = up) along a 3D polyline."""
    P = [Vector(p) for p in pts]
    upv = Vector(up_hint).normalized()
    n = len(profile)
    verts = []
    for i, p in enumerate(P):
        if closed:
            t = P[(i + 1) % len(P)] - P[(i - 1) % len(P)]
        elif i == 0:
            t = P[1] - P[0]
        elif i == len(P) - 1:
            t = P[-1] - P[-2]
        else:
            t = P[i + 1] - P[i - 1]
        t.normalize()
        s = t.cross(upv)
        if s.length < 1e-5:
            s = Vector((1.0, 0.0, 0.0))
        s.normalize()
        u = s.cross(t).normalized()
        for pu, pv in profile:
            verts.append(tuple(p + s * pu + u * pv))
    faces = []
    seg_count = len(P) if closed else len(P) - 1
    for i in range(seg_count):
        a = i * n
        b = ((i + 1) % len(P)) * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((a + j, a + k, b + k, b + j))
    if caps and not closed:
        faces.append(tuple(reversed(range(n))))
        faces.append(tuple(range((len(P) - 1) * n, len(P) * n)))
    return _mk_obj(name, verts, faces, mat, smooth_angle)


def rounded_rect(w, h, r, segs=4):
    """Closed rounded-rectangle polygon centred on 0, CCW."""
    pts = []
    hw, hh = w * 0.5, h * 0.5
    r = min(r, hw, hh)
    corners = [(hw - r, hh - r, 0.0), (-(hw - r), hh - r, PI / 2),
               (-(hw - r), -(hh - r), PI), (hw - r, -(hh - r), 3 * PI / 2)]
    for cx, cy, a0 in corners:
        for s in range(segs + 1):
            a = a0 + (PI / 2) * s / segs
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def tube_path(name, pts, radius, mat, ring_n=10, closed=False, caps=True, smooth_angle=48.0):
    prof = [(radius * math.cos(2.0 * PI * j / ring_n), radius * math.sin(2.0 * PI * j / ring_n))
            for j in range(ring_n)]
    return sweep_profile(name, pts, prof, mat, up_hint=(0.0, 0.0, 1.0), smooth_angle=smooth_angle,
                         closed=closed, caps=caps)


def solidify_bevel(obj, thickness, bevel=0.0, offset=0.0):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    m = obj.modifiers.new("Solidify", "SOLIDIFY")
    m.thickness = thickness
    m.offset = offset
    bpy.ops.object.modifier_apply(modifier=m.name)
    if bevel > 0.0:
        b = obj.modifiers.new("Bevel", "BEVEL")
        b.width = bevel
        b.segments = 2
        b.limit_method = "ANGLE"
        b.angle_limit = math.radians(55.0)
        bpy.ops.object.modifier_apply(modifier=b.name)
    return obj


def grid_shell(name, rows, mat, thickness=0.02, bevel=0.006, smooth_angle=40.0):
    """Thin solid panel from a grid of 3D points."""
    nr, nc = len(rows), len(rows[0])
    verts = [tuple(p) for row in rows for p in row]
    faces = []
    for i in range(nr - 1):
        for j in range(nc - 1):
            a = i * nc + j
            faces.append((a, a + 1, a + nc + 1, a + nc))
    obj = _mk_obj(name, verts, faces, mat, smooth_angle)
    solidify_bevel(obj, thickness, bevel)
    return obj


def loft_multi(name, sections, mats, face_mat=None, smooth_angle=42.0):
    """Closed loft with a material list and a per-face material picker."""
    n = len(sections[0][1])
    verts = []
    for x, ring_pts in sections:
        for y, z in ring_pts:
            verts.append((x, y, z))
    faces = []
    for s in range(len(sections) - 1):
        a, b = s * n, (s + 1) * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((a + j, a + k, b + k, b + j))
    faces.append(tuple(reversed(range(n))))
    faces.append(tuple(range((len(sections) - 1) * n, len(sections) * n)))
    obj = _mk_obj(name, verts, faces, mats, smooth_angle)
    if face_mat is not None:
        for p in obj.data.polygons:
            p.material_index = face_mat(p.center, p)
    return obj


def interp_rows(rows, x, col):
    """Piecewise-linear interpolation over a table sorted by descending x."""
    if x >= rows[0][0]:
        return rows[0][col]
    if x <= rows[-1][0]:
        return rows[-1][col]
    for a, b in zip(rows, rows[1:]):
        if b[0] <= x <= a[0]:
            t = (a[0] - x) / (a[0] - b[0]) if a[0] != b[0] else 0.0
            return a[col] + (b[col] - a[col]) * t
    return rows[-1][col]


def body_ring(hw, z_bot, z_belt, z_top, top_hw, crown):
    """Smooth 22-point closed cross-section: rocker, side bulge, shoulder, crown."""
    bottom_hw = hw * 0.80
    bulge_z = z_bot + (z_belt - z_bot) * 0.52
    dz_top = z_top - z_belt
    half = [
        (0.0, z_bot),
        (bottom_hw * 0.60, z_bot),
        (bottom_hw, z_bot + 0.012),
        (bottom_hw + (hw - bottom_hw) * 0.55, z_bot + (bulge_z - z_bot) * 0.55),
        (hw, bulge_z),
        (hw - (hw - top_hw) * 0.10, bulge_z + (z_belt - bulge_z) * 0.62),
        ((hw + top_hw) * 0.5 + (hw - top_hw) * 0.10, z_belt - 0.018),
        (top_hw + (hw - top_hw) * 0.30, z_belt),
        (top_hw, z_belt + dz_top * 0.80),
        (top_hw * 0.62, z_top + crown * 0.70),
        (top_hw * 0.27, z_top + crown * 0.94),
        (0.0, z_top + crown),
    ]
    return half + [(-y, z) for y, z in reversed(half[1:-1])]


class BodyTable:
    """Body station table: rows are (x, hw, z_bot, z_belt, z_top, top_hw, crown)."""

    def __init__(self, rows):
        self.rows = rows

    def at(self, x):
        return tuple(interp_rows(self.rows, x, i) for i in range(1, 7))

    def surf_z(self, x, y):
        hw, z_bot, z_belt, z_top, top_hw, crown = self.at(x)
        d = min(abs(y) / max(top_hw, 1e-3), 1.0)
        return z_top + crown * (1.0 - d * d) + (0.0 if d <= 1.0 else 0.0)

    def side_y(self, x, z):
        hw, z_bot, z_belt, z_top, top_hw, crown = self.at(x)
        ring_pts = body_ring(hw, z_bot, z_belt, z_top, top_hw, crown)[:12]
        if z <= ring_pts[0][1]:
            return 0.0
        for (y0, z0), (y1, z1) in zip(ring_pts, ring_pts[1:]):
            if z0 <= z <= z1 and z1 > z0:
                t = (z - z0) / (z1 - z0)
                return y0 + (y1 - y0) * t
        return ring_pts[-1][0]


def canopy_ring(hb, wt, zb, zt, crown=0.020):
    """Greenhouse cross-section: buried base, tumblehome side glass, crowned roof."""
    half = [(0.0, zb), (hb * 0.55, zb)]
    for t in (0.0, 0.30, 0.62, 0.86, 1.0):
        y = hb + (wt - hb) * (t ** 0.85)
        half.append((y, zb + (zt - zb) * t))
    half.append((wt * 0.62, zt + crown * 0.72))
    half.append((wt * 0.26, zt + crown * 0.96))
    half.append((0.0, zt + crown))
    return half + [(-y, z) for y, z in reversed(half[1:-1])]


def arch_flare(name, cx, cz, r, side, table, mat, a0=-14.0, a1=194.0, steps=30, wide=1.0):
    """Flared wheel-arch lip swept around the arch and glued to the body side."""
    cols = [(r + 0.050, -0.030), (r + 0.058, 0.038), (r + 0.086, 0.058), (r + 0.116, 0.040),
            (r + 0.134, -0.022), (r + 0.118, -0.050), (r + 0.086, -0.058), (r + 0.060, -0.046)]
    cols = [(rr, prot * wide) for rr, prot in cols]
    n = len(cols)
    verts = []
    for s in range(steps + 1):
        a = math.radians(a0 + (a1 - a0) * s / steps)
        ca, sa = math.cos(a), math.sin(a)
        for rr, prot in cols:
            x = cx + rr * ca
            z = cz + rr * sa
            _, _, z_belt, _, thw, _ = table.at(x)
            yw = table.side_y(x, min(max(z, 0.26), z_belt))
            verts.append((x, side * (yw + prot), z))
    faces = []
    for s in range(steps):
        a = s * n
        b = (s + 1) * n
        for k in range(n):
            k2 = (k + 1) % n
            faces.append((a + k, a + k2, b + k2, b + k))
    faces.append(tuple(range(n)))
    faces.append(tuple(reversed(range(steps * n, (steps + 1) * n))))
    return _mk_obj(name, verts, faces, mat, smooth_angle=44.0)


def make_muscle_wheel(prefix, anchor, radius, width, mats):
    """Magnum-style five-spoke wheel: lathed tyre/barrel, dished face, rotor, caliper."""
    tire, rim, dark, disc, caliper, chrome = mats
    r, w = radius, width
    parts = []
    tire_prof = [
        (r * 0.615, -w * 0.43), (r * 0.70, -w * 0.485), (r * 0.82, -w * 0.505), (r * 0.935, -w * 0.475),
        (r * 0.985, -w * 0.37), (r * 0.999, -w * 0.24), (r, -w * 0.08), (r, w * 0.08), (r * 0.999, w * 0.24),
        (r * 0.985, w * 0.37), (r * 0.935, w * 0.475), (r * 0.82, w * 0.505), (r * 0.70, w * 0.485), (r * 0.615, w * 0.43),
    ]
    parts.append(lathe(prefix + "_Tire", tire_prof, tire, segments=72, smooth_angle=38.0))
    rim_prof = [
        (r * 0.585, -w * 0.42), (r * 0.640, -w * 0.455), (r * 0.660, -w * 0.43), (r * 0.655, -w * 0.385),
        (r * 0.60, -w * 0.34), (r * 0.60, w * 0.34), (r * 0.655, w * 0.385), (r * 0.660, w * 0.43),
        (r * 0.640, w * 0.455), (r * 0.585, w * 0.42),
    ]
    parts.append(lathe(prefix + "_RimBarrel", rim_prof, rim, segments=64, smooth_angle=35.0))
    for face in (-1.0, 1.0):
        dish = [
            (r * 0.14, face * w * 0.15), (r * 0.60, face * w * 0.34),
            (r * 0.60, face * w * 0.31), (r * 0.14, face * w * 0.12),
        ]
        parts.append(lathe(f"{prefix}_Dish_{face:+.0f}", dish, dark, segments=48, smooth_angle=40.0))
        hub = [(r * 0.02, face * w * 0.445), (r * 0.155, face * w * 0.445), (r * 0.178, face * w * 0.40),
               (r * 0.178, face * w * 0.27), (r * 0.02, face * w * 0.25)]
        parts.append(lathe(f"{prefix}_Hub_{face:+.0f}", hub, chrome, segments=28, smooth_angle=35.0))
        for s in range(5):
            ang = 2.0 * PI * s / 5.0 + 0.30
            for seg in range(3):
                t0, t1 = seg / 3.0, (seg + 1) / 3.0
                r0, r1 = r * (0.155 + 0.44 * t0), r * (0.155 + 0.44 * t1)
                rm = (r0 + r1) * 0.5
                wdt = 0.085 * (1.0 - 0.30 * (t0 + t1) * 0.5)
                parts.append(box(f"{prefix}_Spoke{face:+.0f}_{s}_{seg}", (r1 - r0 + r * 0.03, 0.040, wdt),
                                 (math.cos(ang) * rm, face * w * (0.425 - 0.010 * t0), math.sin(ang) * rm),
                                 chrome, bevel=0.011, rot=(0.0, -ang, 0.0)))
        for s in range(5):
            ang = 2.0 * PI * s / 5.0 + 0.30 + PI / 5.0
            parts.append(cyl(f"{prefix}_Lug{face:+.0f}_{s}", r * 0.030, 0.028,
                             (math.cos(ang) * r * 0.208, face * w * 0.468, math.sin(ang) * r * 0.208),
                             dark, axis="Y", verts=8))
    side = 1.0 if anchor[1] > 0 else -1.0
    y0 = -side * w * 0.12
    rotor = [(r * 0.20, -0.013), (r * 0.56, -0.013), (r * 0.56, 0.013), (r * 0.20, 0.013)]
    parts.append(lathe(prefix + "_Rotor", rotor, disc, segments=48, loc=(0.0, y0, 0.0), smooth_angle=35.0))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=10, radius=r * 0.15, location=(0.0, y0, 0.0))
    hat = bpy.context.active_object
    hat.name = prefix + "_Hat"
    hat.scale = (1.0, 0.55, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    _finish(hat, disc, bevel=0.0, smooth_angle=60.0)
    parts.append(hat)
    parts.append(box(prefix + "_Caliper", (0.085, 0.064, 0.175), (-r * 0.40, y0, r * 0.20), caliper,
                     bevel=0.012, rot=(0.0, math.radians(24), 0.0)))
    return parts


# =========================================================================== muscle car
MUSCLE_BODY = [
    # x,     hw,    z_bot, z_belt, z_top, top_hw, crown
    (2.50, 0.700, 0.360, 0.595, 0.635, 0.520, 0.010),
    (2.44, 0.860, 0.310, 0.700, 0.745, 0.650, 0.020),
    (2.30, 0.930, 0.280, 0.780, 0.830, 0.710, 0.025),
    (2.05, 0.975, 0.255, 0.850, 0.910, 0.750, 0.030),
    (1.75, 1.000, 0.245, 0.880, 0.945, 0.760, 0.030),
    (1.42, 1.015, 0.240, 0.900, 0.965, 0.760, 0.030),
    (1.10, 1.005, 0.240, 0.908, 0.968, 0.760, 0.030),
    (0.88, 0.995, 0.240, 0.922, 0.982, 0.770, 0.030),
    (0.60, 0.990, 0.240, 0.936, 0.996, 0.780, 0.030),
    (0.15, 0.990, 0.240, 0.950, 1.008, 0.790, 0.030),
    (-0.35, 0.992, 0.240, 0.960, 1.015, 0.790, 0.030),
    (-0.80, 1.003, 0.240, 0.970, 1.020, 0.790, 0.030),
    (-1.15, 1.028, 0.240, 0.980, 1.028, 0.795, 0.030),
    (-1.43, 1.060, 0.240, 0.990, 1.035, 0.800, 0.030),
    (-1.75, 1.053, 0.248, 0.988, 1.033, 0.800, 0.030),
    (-2.05, 1.020, 0.265, 0.972, 1.018, 0.790, 0.030),
    (-2.28, 0.965, 0.295, 0.950, 0.992, 0.775, 0.028),
    (-2.42, 0.885, 0.330, 0.920, 0.958, 0.720, 0.022),
    (-2.48, 0.750, 0.385, 0.860, 0.890, 0.600, 0.015),
]

MUSCLE_CANOPY = [
    # x,     wt,    zt
    (0.92, 0.720, 1.020),
    (0.70, 0.675, 1.130),
    (0.46, 0.630, 1.240),
    (0.22, 0.600, 1.295),
    (-0.02, 0.588, 1.312),
    (-0.24, 0.584, 1.316),
    (-0.30, 0.584, 1.312),
    (-0.44, 0.586, 1.305),
    (-0.62, 0.600, 1.282),
    (-0.92, 0.645, 1.205),
    (-1.22, 0.710, 1.110),
    (-1.46, 0.760, 1.042),
    (-1.60, 0.775, 1.020),
]


def build_muscle():
    """1969-style American muscle fastback: sculpted shell, flared arches, chrome, magnum wheels."""
    reset_scene()
    paint = material("MAT_MusclePaint", (0.44, 0.032, 0.028), metallic=0.25, roughness=0.30,
                     coat=1.0, coat_roughness=0.045)
    stripe = material("MAT_MuscleStripe", (0.018, 0.019, 0.022), metallic=0.10, roughness=0.42)
    trim = material("MAT_MuscleTrim", (0.020, 0.022, 0.026), metallic=0.25, roughness=0.52)
    chrome = material("MAT_MuscleChrome", (0.86, 0.88, 0.92), metallic=1.0, roughness=0.075)
    glass = material("MAT_MuscleGlass", (0.012, 0.026, 0.040), metallic=0.40, roughness=0.045)
    head = material("MAT_MuscleHeadlight", (0.96, 0.95, 0.90), metallic=0.0, roughness=0.08,
                    emission=(0.90, 0.92, 0.86), emission_strength=1.5)
    tail = material("MAT_MuscleTailRed", (0.62, 0.02, 0.02), metallic=0.0, roughness=0.16,
                    emission=(1.0, 0.04, 0.02), emission_strength=1.7)
    amber = material("MAT_MuscleAmber", (0.90, 0.36, 0.02), metallic=0.0, roughness=0.22,
                     emission=(0.9, 0.30, 0.02), emission_strength=0.7)
    tire = material("MAT_MuscleTire", (0.020, 0.021, 0.024), metallic=0.0, roughness=0.88)
    rim = material("MAT_MuscleRim", (0.80, 0.82, 0.86), metallic=1.0, roughness=0.12)
    rimdark = material("MAT_MuscleRimDark", (0.035, 0.036, 0.040), metallic=0.45, roughness=0.40)
    disc = material("MAT_MuscleDisc", (0.42, 0.43, 0.46), metallic=0.90, roughness=0.34)
    caliper = material("MAT_MuscleCaliper", (0.62, 0.045, 0.03), metallic=0.30, roughness=0.35)

    front_x, rear_x = 1.42, -1.43
    half_track = 0.86
    r_front, r_rear = 0.36, 0.38
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    table = BodyTable(MUSCLE_BODY)
    chassis = []

    # ---- sculpted body shell + wheel wells + flared lips -------------------
    sections = [(row[0], body_ring(*row[1:])) for row in MUSCLE_BODY]
    body = loft("M_Body", sections, paint, smooth_angle=60.0)
    cut_wheel_arches(body, [(anchor, r_front if "F" in name else r_rear) for name, anchor in anchors.items()])
    chassis.append(body)
    for name, anchor in anchors.items():
        r = r_front if "F" in name else r_rear
        for side in (1.0, -1.0):
            chassis.append(arch_flare(f"M_Arch{name[-2:]}_{side:+.0f}", anchor[0], anchor[2], r, side, table, paint))

    # ---- greenhouse: one lofted canopy, paint/glass split per face ----------
    canopy_sections = []
    for x, wt, zt in MUSCLE_CANOPY:
        hb = table.at(x)[4] + 0.060
        zb = table.at(x)[2] - 0.075
        canopy_sections.append((x, canopy_ring(hb, wt, zb, zt)))

    def canopy_mat(c, _poly):
        wt = interp_rows(MUSCLE_CANOPY, c.x, 1)
        zt = interp_rows(MUSCLE_CANOPY, c.x, 2)
        zb = table.at(c.x)[2] - 0.075
        if c.z >= zt + 0.002:  # roof surface strip
            return 1 if (c.x > 0.34 or c.x < -0.66) else 0
        if c.z > zt - 0.20 * (zt - zb):  # cant rail along the roof edge
            return 0
        if c.x >= 0.36:  # A-pillar
            return 0
        if -0.305 <= c.x <= -0.235:  # B-pillar
            return 0
        if c.x <= -0.70:  # fastback sail panel
            return 0
        return 1  # side glass

    canopy = loft_multi("M_Canopy", canopy_sections, [paint, glass], canopy_mat, smooth_angle=52.0)
    chassis.append(canopy)

    # ---- hood panel, stripes, scoops, pins, cowl vent ----------------------
    hood_rows = []
    for i in range(13):
        x = 0.90 + (2.35 - 0.90) * i / 12.0
        row = []
        for j in range(11):
            y = -0.665 + 1.33 * j / 10.0
            row.append((x, y, table.surf_z(x, y) + 0.012))
        hood_rows.append(row)
    chassis.append(grid_shell("M_Hood", hood_rows, paint, thickness=0.020, bevel=0.006))
    for sy, y0, y1 in ((1.0, 0.045, 0.215), (-1.0, -0.215, -0.045)):
        rows = []
        for i in range(13):
            x = 0.905 + (2.345 - 0.905) * i / 12.0
            rows.append([(x, y0 + (y1 - y0) * j / 4.0, table.surf_z(x, y0 + (y1 - y0) * j / 4.0) + 0.027)
                         for j in range(5)])
        chassis.append(grid_shell(f"M_HoodStripe{sy:+.0f}", rows, stripe, thickness=0.006, bevel=0.0))
    for side in (1.0, -1.0):
        zc = table.surf_z(1.50, side * 0.34) + 0.024
        chassis.append(box(f"M_Scoop_{side:+.0f}", (0.58, 0.25, 0.085), (1.48, side * 0.34, zc + 0.018),
                           paint, bevel=0.030))
        chassis.append(box(f"M_ScoopInlet_{side:+.0f}", (0.030, 0.185, 0.048), (1.775, side * 0.34, zc + 0.028),
                           trim, bevel=0.008))
        for k in range(2):
            chassis.append(box(f"M_ScoopBar_{side:+.0f}_{k}", (0.012, 0.180, 0.008),
                               (1.790, side * 0.34, zc + 0.014 + k * 0.028), chrome, bevel=0.002))
        for hx in (0.99, 2.24):
            zp = table.surf_z(hx, side * 0.53) + 0.026
            chassis.append(cyl(f"M_HoodPin_{side:+.0f}_{hx}", 0.022, 0.022, (hx, side * 0.53, zp), chrome, axis="Z", verts=14))
            chassis.append(cyl(f"M_HoodPinCore_{side:+.0f}_{hx}", 0.009, 0.026, (hx, side * 0.53, zp + 0.004), trim, axis="Z", verts=10))
    chassis.append(box("M_CowlVent", (0.055, 0.92, 0.016), (0.955, 0.0, table.surf_z(0.955, 0.0) + 0.006),
                       trim, bevel=0.008))

    # ---- trunk lid, stripes, deck seams, fuel cap, spoiler -----------------
    for sy, y0, y1 in ((1.0, 0.045, 0.215), (-1.0, -0.215, -0.045)):
        rows = []
        for i in range(11):
            x = -1.66 + (-2.41 + 1.66) * i / 10.0
            rows.append([(x, y0 + (y1 - y0) * j / 4.0, table.surf_z(x, y0 + (y1 - y0) * j / 4.0) + 0.007)
                         for j in range(5)])
        chassis.append(grid_shell(f"M_DeckStripe{sy:+.0f}", rows, stripe, thickness=0.006, bevel=0.0))
    for side in (1.0, -1.0):
        pts = [(-1.66 + (-2.40 + 1.66) * i / 14.0, side * 0.585,
                table.surf_z(-1.66 + (-2.40 + 1.66) * i / 14.0, 0.585) + 0.004) for i in range(15)]
        chassis.append(tube_path(f"M_TrunkSeamSide{side:+.0f}", pts, 0.0065, trim, ring_n=8))
    for tx in (-1.66, -2.40):
        pts = [(tx, -0.585 + 1.17 * i / 12.0, table.surf_z(tx, -0.585 + 1.17 * i / 12.0) + 0.004) for i in range(13)]
        chassis.append(tube_path(f"M_TrunkSeamX_{tx}", pts, 0.0065, trim, ring_n=8))
    chassis.append(cyl("M_FuelCap", 0.062, 0.020, (-1.90, -0.50, table.surf_z(-1.90, -0.50) + 0.014), chrome, axis="Z", verts=28, bevel=0.006))
    chassis.append(cyl("M_FuelCapCore", 0.044, 0.024, (-1.90, -0.50, table.surf_z(-1.90, -0.50) + 0.016), trim, axis="Z", verts=24))
    # Ducktail spoiler.
    wing_z = table.surf_z(-2.27, 0.0) + 0.100
    wing_prof = [(0.115, -0.006), (0.125, 0.026), (-0.112, 0.055), (-0.128, 0.022), (-0.10, -0.012)]
    wpts = [(-2.27, -0.80 + 1.60 * i / 20.0, wing_z) for i in range(21)]
    chassis.append(sweep_profile("M_Spoiler", wpts, wing_prof, paint, smooth_angle=35.0))
    for side in (1.0, -1.0):
        chassis.append(box(f"M_SpoilerEnd_{side:+.0f}", (0.29, 0.026, 0.110), (-2.272, side * 0.815, wing_z + 0.020), trim, bevel=0.010))
        chassis.append(box(f"M_SpoilerPylon_{side:+.0f}", (0.060, 0.050, 0.11), (-2.27, side * 0.44, wing_z - 0.040), trim, bevel=0.012))

    # ---- front fascia: grille, lamps, bumper, valance, chin spoiler ---------
    chassis.append(box("M_GrilleBack", (0.020, 1.330, 0.205), (2.508, 0.0, 0.520), trim, bevel=0.006))
    chassis.append(box("M_GrilleFrameTop", (0.034, 1.380, 0.028), (2.518, 0.0, 0.632), chrome, bevel=0.010))
    chassis.append(box("M_GrilleFrameBot", (0.034, 1.380, 0.028), (2.518, 0.0, 0.412), chrome, bevel=0.010))
    for side in (1.0, -1.0):
        chassis.append(box(f"M_GrilleFrameSide_{side:+.0f}", (0.034, 0.028, 0.240), (2.518, side * 0.676, 0.522), chrome, bevel=0.010))
    for k, gz in enumerate((0.462, 0.522, 0.582)):
        chassis.append(tube_path(f"M_GrilleBar{k}", [(2.524, -0.648 + 1.296 * i / 16.0, gz) for i in range(17)], 0.0075, chrome, ring_n=8))
    for side in (1.0, -1.0):
        for ly, lr in ((0.440, 0.086), (0.205, 0.050)):
            y = side * ly
            bpy.ops.mesh.primitive_torus_add(major_segments=36, minor_segments=10, major_radius=lr + 0.012, minor_radius=0.014,
                                             location=(2.520, y, 0.522), rotation=(0.0, PI / 2, 0.0))
            bez = bpy.context.active_object
            bez.name = f"M_LampBezel_{side:+.0f}_{ly}"
            chassis.append(_finish(bez, chrome, bevel=0.0, smooth_angle=50.0))
            chassis.append(cyl(f"M_LampLens_{side:+.0f}_{ly}", lr, 0.022, (2.520, y, 0.522), head, axis="X", verts=32))
            chassis.append(cyl(f"M_LampCore_{side:+.0f}_{ly}", lr * 0.52, 0.020, (2.532, y, 0.522), chrome, axis="X", verts=20))
    # Front bumper: swept chrome bar that wraps into the fenders.
    bpath = []
    for i in range(41):
        y = -0.95 + 1.90 * i / 40.0
        ay = abs(y)
        t = max(0.0, ay - 0.45) / 0.50
        bpath.append((2.568 - 0.42 * (t ** 2.2), y, 0.385))
    chassis.append(sweep_profile("M_FrontBumper", bpath, rounded_rect(0.088, 0.140, 0.034, segs=4), chrome, smooth_angle=35.0))
    chassis.append(box("M_FrontValance", (0.055, 1.46, 0.125), (2.418, 0.0, 0.262), trim, bevel=0.020))
    for side in (1.0, -1.0):
        chassis.append(box(f"M_TurnSignal_{side:+.0f}", (0.030, 0.150, 0.046), (2.446, side * 0.60, 0.262), amber, bevel=0.010))
    chassis.append(box("M_ChinSpoiler", (0.190, 1.46, 0.022), (2.440, 0.0, 0.196), trim, bevel=0.008, rot=(0.0, math.radians(-4), 0.0)))
    chassis.append(box("M_ChinLip", (0.030, 1.44, 0.040), (2.528, 0.0, 0.208), trim, bevel=0.010))

    # ---- rear fascia: tail panel, three-bar lamps, bumper, valance, pipes ---
    chassis.append(box("M_TailPanel", (0.024, 1.470, 0.215), (-2.492, 0.0, 0.640), trim, bevel=0.008))
    chassis.append(cyl("M_TailEmblem", 0.062, 0.022, (-2.506, 0.0, 0.640), chrome, axis="X", verts=26, bevel=0.005))
    for side in (1.0, -1.0):
        yc = side * 0.430
        chassis.append(box(f"M_TailBezel_{side:+.0f}", (0.016, 0.330, 0.175), (-2.503, yc, 0.640), chrome, bevel=0.014))
        for k in (-1, 0, 1):
            chassis.append(box(f"M_TailBar_{side:+.0f}_{k}", (0.024, 0.058, 0.130), (-2.514, yc + k * 0.100, 0.640), tail, bevel=0.010))
    rpath = []
    for i in range(41):
        y = -0.95 + 1.90 * i / 40.0
        ay = abs(y)
        t = max(0.0, ay - 0.45) / 0.50
        rpath.append((-2.560 + 0.42 * (t ** 2.2), y, 0.400))
    chassis.append(sweep_profile("M_RearBumper", rpath, rounded_rect(0.088, 0.140, 0.034, segs=4), chrome, smooth_angle=35.0))
    chassis.append(box("M_RearValance", (0.055, 1.47, 0.115), (-2.425, 0.0, 0.300), trim, bevel=0.018))
    for side in (1.0, -1.0):
        for ey in (0.500, 0.615):
            chassis.append(cyl(f"M_Exhaust_{side:+.0f}_{ey}", 0.045, 0.220, (-2.520, side * ey, 0.248), chrome, axis="X", verts=22, bevel=0.006))
            chassis.append(cyl(f"M_ExhaustBore_{side:+.0f}_{ey}", 0.035, 0.020, (-2.632, side * ey, 0.248), trim, axis="X", verts=20))

    # ---- side details ------------------------------------------------------
    for side in (1.0, -1.0):
        # Door shut lines follow the body side curvature.
        for sx in (0.885, -0.700):
            z_top_seam = table.at(sx)[2] - 0.012
            pts = [(sx, side * (table.side_y(sx, 0.305 + (z_top_seam - 0.305) * i / 14.0) + 0.0035),
                    0.305 + (z_top_seam - 0.305) * i / 14.0) for i in range(15)]
            chassis.append(tube_path(f"M_DoorSeam_{side:+.0f}_{sx}", pts, 0.0062, trim, ring_n=8))
        # Chrome body-side trim strip along the doors.
        pts = [(x, side * (table.side_y(x, 0.640) + 0.003), 0.640) for x in [(-1.04 + 2.10 * i / 16.0) for i in range(17)]]
        pts = [(x, side * (table.side_y(x, 0.640) + 0.003), 0.640) for x in [(-1.04 + 2.10 * i / 16.0) for i in range(17)]]
        chassis.append(tube_path(f"M_SideTrim_{side:+.0f}", pts, 0.0085, chrome, ring_n=10))
        # Rocker trim.
        pts = [(x, side * (table.side_y(x, 0.292) + 0.006), 0.292) for x in [(-0.92 + 1.80 * i / 12.0) for i in range(13)]]
        chassis.append(tube_path(f"M_Rocker_{side:+.0f}", pts, 0.013, trim, ring_n=10))
        # Door handle.
        hy = table.side_y(-0.50, 0.845)
        chassis.append(box(f"M_HandleRecess_{side:+.0f}", (0.21, 0.030, 0.055), (-0.50, side * (hy + 0.004), 0.845), trim, bevel=0.012))
        chassis.append(box(f"M_Handle_{side:+.0f}", (0.165, 0.034, 0.036), (-0.50, side * (hy + 0.020), 0.848), chrome, bevel=0.012))
        # Side marker lamps.
        chassis.append(box(f"M_MarkerFront_{side:+.0f}", (0.105, 0.028, 0.040),
                           (1.02, side * (table.side_y(1.02, 0.560) + 0.008), 0.560), amber, bevel=0.011))
        chassis.append(box(f"M_MarkerRear_{side:+.0f}", (0.105, 0.028, 0.040),
                           (-1.96, side * (table.side_y(-1.96, 0.630) + 0.008), 0.630), tail, bevel=0.011))
        # Fender vents behind the front wheel.
        for k, vx in enumerate((0.700, 0.775, 0.850)):
            chassis.append(box(f"M_Vent_{side:+.0f}_{k}", (0.030, 0.030, 0.170),
                               (vx, side * (table.side_y(vx, 0.760) + 0.002), 0.760), trim, bevel=0.009))
        # Bullet racing mirror on a short stalk.
        my = table.side_y(0.86, 0.980)
        chassis.append(tube_path(f"M_MirrorStalk_{side:+.0f}", [(0.86, side * (my - 0.02), 0.965), (0.85, side * (my + 0.038), 0.998)], 0.015, chrome, ring_n=10))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0, location=(0.842, side * (my + 0.052), 1.008))
        mh = bpy.context.active_object
        mh.name = f"M_MirrorHead_{side:+.0f}"
        mh.scale = (0.068, 0.082, 0.060)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        _finish(mh, chrome, bevel=0.0, smooth_angle=60.0)
        chassis.append(mh)
        chassis.append(cyl(f"M_MirrorGlass_{side:+.0f}", 0.050, 0.008, (0.782, side * (my + 0.052), 1.008), glass, axis="X", verts=24))
        # Chrome drip rail framing the side glass along the roof cant rail.
        rail = []
        for i in range(15):
            rx = 0.90 + (-1.56 - 0.90) * i / 14.0
            wt = interp_rows(MUSCLE_CANOPY, rx, 1)
            zt = interp_rows(MUSCLE_CANOPY, rx, 2)
            hb = table.at(rx)[4] + 0.060
            zb = table.at(rx)[2] - 0.075
            t = 0.86
            rail.append((rx, side * (hb + (wt - hb) * (t ** 0.85) + 0.004), zb + (zt - zb) * t))
        chassis.append(tube_path(f"M_DripRail_{side:+.0f}", rail, 0.0075, chrome, ring_n=8))
    # Single slim antenna on the left front fender.
    az = table.surf_z(1.05, 0.78)
    chassis.append(tube_path("M_Antenna", [(1.05, 0.78, az - 0.01), (1.045, 0.78, az + 0.07), (0.90, 0.795, az + 0.44)], 0.0045, chrome, ring_n=8))
    chassis.append(cyl("M_AntennaBase", 0.019, 0.028, (1.05, 0.78, az + 0.006), chrome, axis="Z", verts=14))

    # ---- wheels ------------------------------------------------------------
    wheel_specs = {}
    for wname, anchor in anchors.items():
        is_front = "F" in wname
        r = r_front if is_front else r_rear
        w = 0.28 if is_front else 0.33
        mats = (tire, rim, rimdark, disc, caliper, chrome)
        wheel_specs[wname] = (anchor, make_muscle_wheel(wname[:-2], anchor, r, w, mats))
    return "muscle", chassis, wheel_specs


# --------------------------------------------------------------------------- sport sedan
def make_sport_wheel(prefix, anchor, radius, width, mats, spokes=6):
    """Six-spoke forged wheel: lathed tyre and barrel, dish, hub cap, rotor and caliper."""
    tire, rim, dark, disc, caliper, cap = mats
    r, w = radius, width
    parts = []
    tire_prof = [
        (r * 0.64, -w * 0.42), (r * 0.72, -w * 0.475), (r * 0.84, -w * 0.495), (r * 0.94, -w * 0.465),
        (r * 0.985, -w * 0.36), (r * 0.999, -w * 0.23), (r, -w * 0.08), (r, w * 0.08), (r * 0.999, w * 0.23),
        (r * 0.985, w * 0.36), (r * 0.94, w * 0.465), (r * 0.84, w * 0.495), (r * 0.72, w * 0.475), (r * 0.64, w * 0.42),
    ]
    parts.append(lathe(prefix + "_Tire", tire_prof, tire, segments=72, smooth_angle=38.0))
    rim_prof = [
        (r * 0.615, -w * 0.41), (r * 0.665, -w * 0.45), (r * 0.690, -w * 0.43), (r * 0.685, -w * 0.375),
        (r * 0.63, -w * 0.34), (r * 0.63, w * 0.34), (r * 0.685, w * 0.375), (r * 0.690, w * 0.43),
        (r * 0.665, w * 0.45), (r * 0.615, w * 0.41),
    ]
    parts.append(lathe(prefix + "_RimBarrel", rim_prof, rim, segments=64, smooth_angle=35.0))
    for face in (-1.0, 1.0):
        dish = [
            (r * 0.16, face * w * 0.16), (r * 0.63, face * w * 0.345),
            (r * 0.63, face * w * 0.31), (r * 0.16, face * w * 0.13),
        ]
        parts.append(lathe(f"{prefix}_Dish_{face:+.0f}", dish, dark, segments=48, smooth_angle=40.0))
        for s in range(spokes):
            ang = 2.0 * PI * s / spokes
            for seg in range(3):
                t0, t1 = seg / 3.0, (seg + 1) / 3.0
                r0, r1 = r * (0.17 + 0.475 * t0), r * (0.17 + 0.475 * t1)
                rm = (r0 + r1) * 0.5
                wdt = 0.062 * (1.0 - 0.22 * (t0 + t1) * 0.5)
                parts.append(box(f"{prefix}_Spoke{face:+.0f}_{s}_{seg}", (r1 - r0 + r * 0.03, 0.036, wdt),
                                 (math.cos(ang) * rm, face * w * (0.40 - 0.008 * t0), math.sin(ang) * rm),
                                 rim, bevel=0.010, rot=(0.0, -ang, 0.0)))
        hub = [(r * 0.02, face * w * 0.43), (r * 0.17, face * w * 0.43), (r * 0.19, face * w * 0.39),
               (r * 0.19, face * w * 0.26), (r * 0.02, face * w * 0.24)]
        parts.append(lathe(f"{prefix}_Hub_{face:+.0f}", hub, rim, segments=28, smooth_angle=35.0))
        cap_disc = [(r * 0.02, face * w * 0.448), (r * 0.095, face * w * 0.448),
                    (r * 0.095, face * w * 0.420), (r * 0.02, face * w * 0.420)]
        parts.append(lathe(f"{prefix}_Cap_{face:+.0f}", cap_disc, cap, segments=24, smooth_angle=35.0))
        for s in range(5):
            ang = 2.0 * PI * s / 5.0 + 0.2
            parts.append(cyl(f"{prefix}_Lug{face:+.0f}_{s}", r * 0.026, 0.026,
                             (math.cos(ang) * r * 0.215, face * w * 0.442, math.sin(ang) * r * 0.215),
                             dark, axis="Y", verts=8))
    side = 1.0 if anchor[1] > 0 else -1.0
    y0 = -side * w * 0.11
    rotor = [(r * 0.24, -0.013), (r * 0.585, -0.013), (r * 0.585, 0.013), (r * 0.24, 0.013)]
    parts.append(lathe(prefix + "_Rotor", rotor, disc, segments=48, loc=(0.0, y0, 0.0), smooth_angle=35.0))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=10, radius=r * 0.17, location=(0.0, y0, 0.0))
    hat = bpy.context.active_object
    hat.name = prefix + "_Hat"
    hat.scale = (1.0, 0.50, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    _finish(hat, disc, bevel=0.0, smooth_angle=60.0)
    parts.append(hat)
    parts.append(box(prefix + "_Caliper", (0.085, 0.064, 0.175), (-r * 0.42, y0, r * 0.20), caliper,
                     bevel=0.014, rot=(0.0, math.radians(24), 0.0)))
    return parts


# =========================================================================== sport sedan
SEDAN_BODY = [
    # x,     hw,    z_bot, z_belt, z_top, top_hw, crown
    (2.36, 0.660, 0.360, 0.585, 0.620, 0.500, 0.010),
    (2.30, 0.800, 0.300, 0.665, 0.710, 0.620, 0.018),
    (2.16, 0.862, 0.270, 0.740, 0.790, 0.680, 0.022),
    (1.95, 0.886, 0.250, 0.800, 0.850, 0.710, 0.025),
    (1.65, 0.896, 0.240, 0.845, 0.895, 0.720, 0.028),
    (1.36, 0.902, 0.240, 0.865, 0.915, 0.720, 0.028),
    (1.05, 0.896, 0.240, 0.878, 0.928, 0.720, 0.028),
    (0.85, 0.891, 0.240, 0.890, 0.940, 0.725, 0.028),
    (0.40, 0.889, 0.240, 0.905, 0.952, 0.730, 0.028),
    (-0.10, 0.889, 0.240, 0.915, 0.960, 0.735, 0.028),
    (-0.65, 0.893, 0.240, 0.925, 0.968, 0.735, 0.028),
    (-1.10, 0.900, 0.240, 0.932, 0.972, 0.735, 0.028),
    (-1.39, 0.906, 0.240, 0.938, 0.975, 0.735, 0.028),
    (-1.70, 0.898, 0.250, 0.935, 0.972, 0.730, 0.028),
    (-2.00, 0.878, 0.270, 0.920, 0.955, 0.710, 0.026),
    (-2.24, 0.840, 0.300, 0.900, 0.930, 0.680, 0.022),
    (-2.34, 0.720, 0.360, 0.840, 0.860, 0.560, 0.015),
]

SEDAN_CANOPY = [
    # x,     wt,    zt
    (0.86, 0.720, 0.985),
    (0.68, 0.685, 1.080),
    (0.50, 0.640, 1.190),
    (0.38, 0.604, 1.262),
    (0.34, 0.592, 1.282),
    (0.28, 0.584, 1.300),
    (0.10, 0.564, 1.360),
    (-0.14, 0.554, 1.398),
    (-0.22, 0.552, 1.400),
    (-0.45, 0.552, 1.400),
    (-0.72, 0.558, 1.390),
    (-0.95, 0.575, 1.360),
    (-1.02, 0.585, 1.345),
    (-1.18, 0.610, 1.290),
    (-1.38, 0.660, 1.180),
    (-1.50, 0.710, 1.060),
    (-1.56, 0.730, 1.000),
]


def sedan_canopy_z(x, y):
    """Approximate canopy top-surface height for surface-mounted parts (wipers)."""
    wt = interp_rows(SEDAN_CANOPY, x, 1)
    zt = interp_rows(SEDAN_CANOPY, x, 2)
    d = min(abs(y) / max(wt, 1e-3), 1.0)
    return zt + 0.020 * (1.0 - d * d)


def build_sedan():
    """1990s JDM four-door sport sedan: three-box shell, chrome window frames, six-spoke alloys."""
    reset_scene()
    paint = material("MAT_SedanPaint", (0.44, 0.50, 0.60), metallic=0.70, roughness=0.30,
                     coat=1.0, coat_roughness=0.05)
    carbon = material("MAT_SedanCarbon", (0.022, 0.024, 0.028), metallic=0.30, roughness=0.40)
    trim = material("MAT_SedanTrim", (0.020, 0.022, 0.026), metallic=0.25, roughness=0.50)
    chrome = material("MAT_SedanChrome", (0.84, 0.86, 0.90), metallic=1.0, roughness=0.08)
    glass = material("MAT_SedanGlass", (0.012, 0.026, 0.040), metallic=0.40, roughness=0.045)
    head = material("MAT_SedanHeadlight", (0.94, 0.96, 1.0), metallic=0.0, roughness=0.08,
                    emission=(0.86, 0.92, 1.0), emission_strength=1.5)
    tail = material("MAT_SedanTailRed", (0.62, 0.02, 0.03), metallic=0.0, roughness=0.16,
                    emission=(1.0, 0.04, 0.03), emission_strength=1.6)
    amber = material("MAT_SedanAmber", (0.90, 0.38, 0.02), metallic=0.0, roughness=0.22,
                     emission=(0.9, 0.32, 0.02), emission_strength=0.7)
    tire = material("MAT_SedanTire", (0.020, 0.021, 0.024), metallic=0.0, roughness=0.88)
    rim = material("MAT_SedanRim", (0.62, 0.45, 0.13), metallic=0.95, roughness=0.22)
    rimdark = material("MAT_SedanRimDark", (0.030, 0.031, 0.035), metallic=0.45, roughness=0.40)
    disc = material("MAT_SedanDisc", (0.42, 0.43, 0.46), metallic=0.90, roughness=0.34)
    caliper = material("MAT_SedanCaliper", (0.05, 0.19, 0.60), metallic=0.30, roughness=0.35)

    front_x, rear_x = 1.36, -1.39
    half_track = 0.83
    r = 0.34
    anchors = {
        "WHEEL_FL": (front_x, half_track, r),
        "WHEEL_FR": (front_x, -half_track, r),
        "WHEEL_RL": (rear_x, half_track, r),
        "WHEEL_RR": (rear_x, -half_track, r),
    }
    table = BodyTable(SEDAN_BODY)
    chassis = []

    # ---- body shell, wheel wells, arch flares ------------------------------
    sections = [(row[0], body_ring(*row[1:])) for row in SEDAN_BODY]
    body = loft("S_Body", sections, paint, smooth_angle=60.0)
    cut_wheel_arches(body, [(anchor, r) for anchor in anchors.values()])
    chassis.append(body)
    for name, anchor in anchors.items():
        for side in (1.0, -1.0):
            chassis.append(arch_flare(f"S_Arch{name[-2:]}_{side:+.0f}", anchor[0], anchor[2], r, side, table, paint,
                                      a0=-12.0, a1=192.0, steps=28))

    # ---- greenhouse: A/B/C pillars, roof and four-door glass ---------------
    canopy_sections = []
    for x, wt, zt in SEDAN_CANOPY:
        hb = table.at(x)[4] + 0.060
        zb = table.at(x)[2] - 0.075
        canopy_sections.append((x, canopy_ring(hb, wt, zb, zt)))

    def canopy_mat(c, _poly):
        wt = interp_rows(SEDAN_CANOPY, c.x, 1)
        zt = interp_rows(SEDAN_CANOPY, c.x, 2)
        zb = table.at(c.x)[2] - 0.075
        if c.z >= zt + 0.002:  # roof strip
            return 1 if (c.x > 0.36 or c.x < -1.00) else 0
        if c.z > zt - 0.20 * (zt - zb):  # cant rail
            return 0
        if c.x >= 0.36:  # A-pillar
            return 0
        if -0.225 <= c.x <= -0.135:  # B-pillar
            return 0
        if c.x <= -1.02:  # C-pillar
            return 0
        return 1  # door glass

    chassis.append(loft_multi("S_Canopy", canopy_sections, [paint, glass], canopy_mat, smooth_angle=52.0))

    # ---- hood: painted panel, carbon centre insert, vents, cowl ------------
    hood_rows = []
    for i in range(13):
        x = 0.84 + (2.28 - 0.84) * i / 12.0
        row = []
        for j in range(11):
            y = -0.615 + 1.230 * j / 10.0
            row.append((x, y, table.surf_z(x, y) + 0.011))
        hood_rows.append(row)
    chassis.append(grid_shell("S_Hood", hood_rows, paint, thickness=0.018, bevel=0.006))
    crows = []
    for i in range(11):
        x = 1.06 + (2.12 - 1.06) * i / 10.0
        crows.append([(x, -0.38 + 0.76 * j / 6.0, table.surf_z(x, -0.38 + 0.76 * j / 6.0) + 0.023) for j in range(7)])
    chassis.append(grid_shell("S_HoodCarbon", crows, carbon, thickness=0.008, bevel=0.004))
    for k, vx in enumerate((1.22, 1.31, 1.40)):
        chassis.append(box(f"S_HoodVent_{k}", (0.045, 0.56, 0.010), (vx, 0.0, table.surf_z(vx, 0.0) + 0.032), trim, bevel=0.004))
    chassis.append(box("S_CowlVent", (0.050, 0.86, 0.014), (0.885, 0.0, table.surf_z(0.885, 0.0) + 0.006), trim, bevel=0.007))

    # ---- front fascia ------------------------------------------------------
    chassis.append(box("S_UpperGrille", (0.020, 0.80, 0.066), (2.368, 0.0, 0.560), trim, bevel=0.006))
    chassis.append(box("S_UpperGrilleBar", (0.016, 0.78, 0.010), (2.380, 0.0, 0.560), chrome, bevel=0.003))
    chassis.append(box("S_GrilleFrameTop", (0.026, 0.86, 0.014), (2.374, 0.0, 0.600), chrome, bevel=0.005))
    for k in range(2):
        chassis.append(box(f"S_LowerSlat_{k}", (0.020, 0.78, 0.011), (2.376, 0.0, 0.468 + k * 0.036), chrome, bevel=0.003))
    chassis.append(box("S_LowerIntake", (0.020, 0.88, 0.100), (2.372, 0.0, 0.486), trim, bevel=0.008))
    for side in (1.0, -1.0):
        # Rectangular headlamp cluster with chrome bezel and projector core.
        y = side * 0.470
        chassis.append(box(f"S_LampBezel_{side:+.0f}", (0.030, 0.350, 0.124), (2.376, y, 0.560), chrome, bevel=0.012))
        chassis.append(box(f"S_LampLens_{side:+.0f}", (0.026, 0.306, 0.090), (2.388, y, 0.560), head, bevel=0.012))
        chassis.append(box(f"S_LampCore_{side:+.0f}", (0.020, 0.112, 0.058), (2.398, y - side * 0.066, 0.560), chrome, bevel=0.010))
        chassis.append(box(f"S_CornerLamp_{side:+.0f}", (0.030, 0.070, 0.070), (2.384, side * 0.672, 0.560), amber, bevel=0.010))
        chassis.append(box(f"S_FogLamp_{side:+.0f}", (0.022, 0.095, 0.046), (2.388, side * 0.560, 0.486), trim, bevel=0.010))
    bpath = []
    for i in range(41):
        y = -0.905 + 1.810 * i / 40.0
        ay = abs(y)
        t = max(0.0, ay - 0.42) / 0.49
        bpath.append((2.408 - 0.36 * (t ** 2.2), y, 0.372))
    chassis.append(sweep_profile("S_FrontBumper", bpath, rounded_rect(0.070, 0.128, 0.030, segs=4), paint, smooth_angle=35.0))
    chassis.append(box("S_Valance", (0.055, 1.30, 0.095), (2.384, 0.0, 0.296), trim, bevel=0.016))
    chassis.append(box("S_ChinLip", (0.150, 1.50, 0.030), (2.404, 0.0, 0.246), trim, bevel=0.010, rot=(0.0, math.radians(-4), 0.0)))
    for side in (1.0, -1.0):
        chassis.append(box(f"S_LipFin_{side:+.0f}", (0.110, 0.030, 0.055), (2.392, side * 0.755, 0.268), trim, bevel=0.010))

    # ---- side: four doors, trim, mirrors, markers, skirts ------------------
    for side in (1.0, -1.0):
        for sx in (0.845, -0.140, -0.920):
            z_hi = table.at(sx)[2] - 0.012
            pts = [(sx, side * (table.side_y(sx, 0.300 + (z_hi - 0.300) * i / 14.0) + 0.0035),
                    0.300 + (z_hi - 0.300) * i / 14.0) for i in range(15)]
            chassis.append(tube_path(f"S_DoorSeam_{side:+.0f}_{sx}", pts, 0.0060, trim, ring_n=8))
        pts = [(x, side * (table.side_y(x, 0.560) + 0.004), 0.560) for x in [(-0.995 + 1.99 * i / 16.0) for i in range(17)]]
        chassis.append(tube_path(f"S_SideMoulding_{side:+.0f}", pts, 0.0105, trim, ring_n=10))
        pts = [(x, side * (table.side_y(x, 0.560) + 0.004), 0.560) for x in [(-0.995 + 1.99 * i / 16.0) for i in range(17)]]
        pts = [(x, side * (table.side_y(x, 0.560) + 0.0065), 0.560) for x in [(-0.995 + 1.99 * i / 16.0) for i in range(17)]]
        chassis.append(tube_path(f"S_SideMouldingChrome_{side:+.0f}", pts, 0.0035, chrome, ring_n=8))
        pts = [(x, side * (table.side_y(x, 0.272) + 0.010), 0.272) for x in [(-1.00 + 1.88 * i / 14.0) for i in range(15)]]
        chassis.append(tube_path(f"S_SideSkirt_{side:+.0f}", pts, 0.023, trim, ring_n=10))
        for hx in (0.215, -0.610):
            hy = table.side_y(hx, 0.850)
            chassis.append(box(f"S_Handle_{side:+.0f}_{hx}", (0.150, 0.030, 0.034), (hx, side * (hy + 0.014), 0.850), chrome, bevel=0.011))
            chassis.append(box(f"S_HandleBase_{side:+.0f}_{hx}", (0.180, 0.022, 0.046), (hx, side * (hy + 0.006), 0.850), trim, bevel=0.010))
        chassis.append(box(f"S_MarkerFront_{side:+.0f}", (0.100, 0.026, 0.038),
                           (1.02, side * (table.side_y(1.02, 0.600) + 0.008), 0.600), amber, bevel=0.010))
        chassis.append(box(f"S_MarkerRear_{side:+.0f}", (0.100, 0.026, 0.038),
                           (-1.92, side * (table.side_y(-1.92, 0.620) + 0.008), 0.620), tail, bevel=0.010))
        # Chrome drip rail along the roof cant rail (frames the side glass).
        rail = []
        for i in range(15):
            rx = 0.84 + (-1.54 - 0.84) * i / 14.0
            wt = interp_rows(SEDAN_CANOPY, rx, 1)
            zt = interp_rows(SEDAN_CANOPY, rx, 2)
            hb = table.at(rx)[4] + 0.060
            zb = table.at(rx)[2] - 0.075
            t = 0.86
            rail.append((rx, side * (hb + (wt - hb) * (t ** 0.85) + 0.004), zb + (zt - zb) * t))
        chassis.append(tube_path(f"S_DripRail_{side:+.0f}", rail, 0.0070, chrome, ring_n=8))
        # Aero mirror: painted shell on a short stalk with a dark glass face.
        my = table.side_y(0.80, 0.960)
        chassis.append(tube_path(f"S_MirrorStalk_{side:+.0f}", [(0.80, side * (my - 0.02), 0.935), (0.79, side * (my + 0.040), 0.968)], 0.016, trim, ring_n=10))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0, location=(0.785, side * (my + 0.062), 0.988))
        mh = bpy.context.active_object
        mh.name = f"S_MirrorHead_{side:+.0f}"
        mh.scale = (0.074, 0.088, 0.062)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        _finish(mh, paint, bevel=0.0, smooth_angle=60.0)
        chassis.append(mh)
        chassis.append(cyl(f"S_MirrorGlass_{side:+.0f}", 0.052, 0.008, (0.716, side * (my + 0.062), 0.988), glass, axis="X", verts=24))

    # ---- rear: lamp bar, plate recess, bumper, lip spoiler, exhausts --------
    chassis.append(box("S_TailPanel", (0.022, 1.380, 0.200), (-2.352, 0.0, 0.690), trim, bevel=0.008))
    chassis.append(box("S_TailBar", (0.022, 1.270, 0.070), (-2.362, 0.0, 0.742), tail, bevel=0.010))
    for k in (-1, 0, 1):
        chassis.append(box(f"S_TailDivider_{k}", (0.026, 0.012, 0.074), (-2.372, k * 0.140, 0.742), chrome, bevel=0.003))
    for side in (1.0, -1.0):
        chassis.append(box(f"S_TailOuter_{side:+.0f}", (0.022, 0.150, 0.100), (-2.362, side * 0.565, 0.712), tail, bevel=0.010))
        chassis.append(box(f"S_TailBezel_{side:+.0f}", (0.014, 0.170, 0.120), (-2.356, side * 0.565, 0.712), chrome, bevel=0.010))
    chassis.append(box("S_PlateRecess", (0.016, 0.360, 0.120), (-2.362, 0.0, 0.612), trim, bevel=0.008))
    rpath = []
    for i in range(41):
        y = -0.885 + 1.770 * i / 40.0
        ay = abs(y)
        t = max(0.0, ay - 0.40) / 0.48
        rpath.append((-2.398 + 0.36 * (t ** 2.2), y, 0.392))
    chassis.append(sweep_profile("S_RearBumper", rpath, rounded_rect(0.070, 0.128, 0.030, segs=4), paint, smooth_angle=35.0))
    chassis.append(box("S_RearValance", (0.055, 1.36, 0.100), (-2.330, 0.0, 0.290), trim, bevel=0.016))
    for side in (1.0, -1.0):
        chassis.append(cyl(f"S_Exhaust_{side:+.0f}", 0.050, 0.200, (-2.430, side * 0.520, 0.270), chrome, axis="X", verts=24, bevel=0.006))
        chassis.append(cyl(f"S_ExhaustBore_{side:+.0f}", 0.039, 0.020, (-2.532, side * 0.520, 0.270), trim, axis="X", verts=20))
    for side in (1.0, -1.0):
        pts = [(-1.60 + (-2.24 + 1.60) * i / 12.0, side * 0.560,
                table.surf_z(-1.60 + (-2.24 + 1.60) * i / 12.0, 0.560) + 0.004) for i in range(13)]
        chassis.append(tube_path(f"S_TrunkSeamSide{side:+.0f}", pts, 0.0060, trim, ring_n=8))
    for tx in (-1.60, -2.24):
        pts = [(tx, -0.560 + 1.120 * i / 10.0, table.surf_z(tx, -0.560 + 1.120 * i / 10.0) + 0.004) for i in range(11)]
        chassis.append(tube_path(f"S_TrunkSeamX_{tx}", pts, 0.0060, trim, ring_n=8))
    # Trunk lip spoiler.
    lip_z = table.surf_z(-2.20, 0.0) + 0.034
    lip_prof = [(0.080, -0.008), (0.086, 0.020), (-0.070, 0.040), (-0.082, 0.014), (-0.060, -0.010)]
    chassis.append(sweep_profile("S_LipSpoiler", [(-2.20, -0.72 + 1.44 * i / 18.0, lip_z) for i in range(19)], lip_prof, paint, smooth_angle=35.0))

    # ---- wipers, roof antenna fin ------------------------------------------
    for k, (wy, wx) in enumerate(((-0.06, 0.800), (0.24, 0.830))):
        pts = []
        for i in range(6):
            x = wx - 0.105 * i / 5.0
            y = wy + 0.44 * i / 5.0
            pts.append((x, y, sedan_canopy_z(x, y) + 0.010))
        chassis.append(tube_path(f"S_Wiper_{k}", pts, 0.0065, trim, ring_n=8))
    chassis.append(box("S_AntennaFin", (0.170, 0.024, 0.070), (-1.12, 0.0, 1.318), paint, bevel=0.010, rot=(0.0, math.radians(-14), 0.0)))

    # ---- wheels ------------------------------------------------------------
    wheel_specs = {}
    for wname, anchor in anchors.items():
        is_front = "F" in wname
        w = 0.24 if is_front else 0.255
        mats = (tire, rim, rimdark, disc, caliper, chrome)
        wheel_specs[wname] = (anchor, make_sport_wheel(wname[:-2], anchor, r, w, mats, spokes=6))
    return "sedan", chassis, wheel_specs


# --------------------------------------------------------------------------- bosozoku
def make_deep_wheel(prefix, anchor, radius, width, mats, spokes=5):
    """Deep-dish five-spoke wheel: polished lip, recessed gold spokes, rotor and caliper."""
    tire, lip, dark, disc, caliper, spoke_m = mats
    r, w = radius, width
    parts = []
    tire_prof = [
        (r * 0.62, -w * 0.42), (r * 0.71, -w * 0.475), (r * 0.83, -w * 0.495), (r * 0.94, -w * 0.465),
        (r * 0.985, -w * 0.36), (r * 0.999, -w * 0.23), (r, -w * 0.08), (r, w * 0.08), (r * 0.999, w * 0.23),
        (r * 0.985, w * 0.36), (r * 0.94, w * 0.465), (r * 0.83, w * 0.495), (r * 0.71, w * 0.475), (r * 0.62, w * 0.42),
    ]
    parts.append(lathe(prefix + "_Tire", tire_prof, tire, segments=72, smooth_angle=38.0))
    # Wide polished outer lip on both sides.
    lip_prof = [
        (r * 0.600, -w * 0.410), (r * 0.660, -w * 0.460), (r * 0.700, -w * 0.440), (r * 0.696, -w * 0.385),
        (r * 0.615, -w * 0.350), (r * 0.615, w * 0.350), (r * 0.696, w * 0.385), (r * 0.700, w * 0.440),
        (r * 0.660, w * 0.460), (r * 0.600, w * 0.410),
    ]
    parts.append(lathe(prefix + "_Lip", lip_prof, lip, segments=72, smooth_angle=35.0))
    barrel = [(r * 0.600, -w * 0.34), (r * 0.618, -w * 0.34), (r * 0.618, w * 0.34), (r * 0.600, w * 0.34)]
    parts.append(lathe(prefix + "_Barrel", barrel, dark, segments=56, smooth_angle=35.0))
    for face in (-1.0, 1.0):
        dish = [
            (r * 0.14, face * w * 0.060), (r * 0.605, face * w * 0.095),
            (r * 0.605, face * w * 0.068), (r * 0.14, face * w * 0.032),
        ]
        parts.append(lathe(f"{prefix}_Dish_{face:+.0f}", dish, dark, segments=48, smooth_angle=40.0))
        for s in range(spokes):
            ang = 2.0 * PI * s / spokes
            for seg in range(3):
                t0, t1 = seg / 3.0, (seg + 1) / 3.0
                r0, r1 = r * (0.155 + 0.445 * t0), r * (0.155 + 0.445 * t1)
                rm = (r0 + r1) * 0.5
                wdt = 0.100 * (1.0 - 0.20 * (t0 + t1) * 0.5)
                parts.append(box(f"{prefix}_Spoke{face:+.0f}_{s}_{seg}", (r1 - r0 + r * 0.04, 0.052, wdt),
                                 (math.cos(ang) * rm, face * w * (0.130 - 0.020 * t0), math.sin(ang) * rm),
                                 spoke_m, bevel=0.014, rot=(0.0, -ang, 0.0)))
        hub = [(r * 0.03, face * w * 0.200), (r * 0.165, face * w * 0.200), (r * 0.190, face * w * 0.160),
               (r * 0.190, face * w * 0.040), (r * 0.03, face * w * 0.030)]
        parts.append(lathe(f"{prefix}_Hub_{face:+.0f}", hub, spoke_m, segments=28, smooth_angle=35.0))
        cap_disc = [(r * 0.02, face * w * 0.214), (r * 0.092, face * w * 0.214),
                    (r * 0.092, face * w * 0.194), (r * 0.02, face * w * 0.194)]
        parts.append(lathe(f"{prefix}_Cap_{face:+.0f}", cap_disc, lip, segments=24, smooth_angle=35.0))
        for s in range(5):
            ang = 2.0 * PI * s / 5.0 + 0.2
            parts.append(cyl(f"{prefix}_Lug{face:+.0f}_{s}", r * 0.026, 0.026,
                             (math.cos(ang) * r * 0.212, face * w * 0.206, math.sin(ang) * r * 0.212),
                             dark, axis="Y", verts=8))
    side = 1.0 if anchor[1] > 0 else -1.0
    y0 = -side * w * 0.11
    rotor = [(r * 0.24, -0.013), (r * 0.585, -0.013), (r * 0.585, 0.013), (r * 0.24, 0.013)]
    parts.append(lathe(prefix + "_Rotor", rotor, disc, segments=48, loc=(0.0, y0, 0.0), smooth_angle=35.0))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=10, radius=r * 0.17, location=(0.0, y0, 0.0))
    hat = bpy.context.active_object
    hat.name = prefix + "_Hat"
    hat.scale = (1.0, 0.50, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    _finish(hat, disc, bevel=0.0, smooth_angle=60.0)
    parts.append(hat)
    parts.append(box(prefix + "_Caliper", (0.085, 0.064, 0.175), (-r * 0.42, y0, r * 0.20), caliper,
                     bevel=0.014, rot=(0.0, math.radians(24), 0.0)))
    return parts


# =========================================================================== bosozoku
BOSO_BODY = [
    # x,     hw,    z_bot, z_belt, z_top, top_hw, crown
    (2.66, 0.820, 0.430, 0.690, 0.740, 0.640, 0.010),
    (2.58, 0.900, 0.380, 0.760, 0.810, 0.700, 0.016),
    (2.42, 0.945, 0.335, 0.815, 0.865, 0.730, 0.020),
    (2.10, 0.975, 0.285, 0.852, 0.902, 0.748, 0.024),
    (1.75, 0.990, 0.262, 0.866, 0.916, 0.752, 0.026),
    (1.50, 0.995, 0.255, 0.872, 0.922, 0.752, 0.026),
    (1.10, 0.990, 0.252, 0.880, 0.930, 0.750, 0.026),
    (0.80, 0.980, 0.250, 0.890, 0.940, 0.755, 0.026),
    (0.40, 0.975, 0.250, 0.900, 0.950, 0.760, 0.026),
    (-0.10, 0.975, 0.250, 0.910, 0.960, 0.765, 0.026),
    (-0.60, 0.980, 0.250, 0.920, 0.970, 0.765, 0.026),
    (-1.05, 0.990, 0.250, 0.930, 0.975, 0.765, 0.026),
    (-1.38, 1.000, 0.250, 0.935, 0.980, 0.765, 0.026),
    (-1.70, 0.990, 0.255, 0.930, 0.975, 0.760, 0.026),
    (-1.98, 0.965, 0.270, 0.915, 0.955, 0.745, 0.024),
    (-2.20, 0.920, 0.300, 0.895, 0.930, 0.720, 0.020),
    (-2.34, 0.840, 0.340, 0.860, 0.890, 0.650, 0.014),
    (-2.40, 0.720, 0.390, 0.800, 0.830, 0.540, 0.008),
]

BOSO_CANOPY = [
    # x,     wt,    zt
    (0.80, 0.725, 0.955),
    (0.62, 0.675, 1.060),
    (0.44, 0.625, 1.175),
    (0.32, 0.592, 1.250),
    (0.26, 0.583, 1.272),
    (0.08, 0.560, 1.300),
    (-0.20, 0.552, 1.312),
    (-0.55, 0.552, 1.312),
    (-0.90, 0.566, 1.295),
    (-1.15, 0.596, 1.245),
    (-1.38, 0.655, 1.150),
    (-1.54, 0.712, 1.040),
    (-1.62, 0.738, 0.985),
]


def boso_canopy_z(x, y):
    """Approximate canopy top-surface height for surface-mounted parts (wipers)."""
    wt = interp_rows(BOSO_CANOPY, x, 1)
    zt = interp_rows(BOSO_CANOPY, x, 2)
    d = min(abs(y) / max(wt, 1e-3), 1.0)
    return zt + 0.020 * (1.0 - d * d)


def build_bosozoku():
    """Kaido-racer bosozoku coupe: long-nose two-door, bolted wide fenders, oil cooler, takeyari pipes, giant wing."""
    reset_scene()
    paint = material("MAT_BosoPaint", (0.36, 0.055, 0.48), metallic=0.40, roughness=0.26,
                     coat=1.0, coat_roughness=0.04)
    accent = material("MAT_BosoAccent", (0.95, 0.50, 0.03), metallic=0.30, roughness=0.28,
                      coat=0.85, coat_roughness=0.06)
    trim = material("MAT_BosoTrim", (0.020, 0.022, 0.026), metallic=0.25, roughness=0.50)
    chrome = material("MAT_BosoChrome", (0.88, 0.90, 0.94), metallic=1.0, roughness=0.10)
    glass = material("MAT_BosoGlass", (0.012, 0.026, 0.040), metallic=0.40, roughness=0.045)
    head = material("MAT_BosoHeadlight", (0.96, 0.95, 0.88), metallic=0.0, roughness=0.08,
                    emission=(0.92, 0.94, 0.84), emission_strength=1.5)
    tail = material("MAT_BosoTailRed", (0.62, 0.02, 0.03), metallic=0.0, roughness=0.16,
                    emission=(1.0, 0.04, 0.03), emission_strength=1.7)
    amber = material("MAT_BosoAmber", (0.90, 0.38, 0.02), metallic=0.0, roughness=0.22,
                     emission=(0.9, 0.32, 0.02), emission_strength=0.7)
    tire = material("MAT_BosoTire", (0.020, 0.021, 0.024), metallic=0.0, roughness=0.88)
    rimplip = material("MAT_BosoRimLip", (0.84, 0.86, 0.90), metallic=1.0, roughness=0.08)
    rim = material("MAT_BosoRim", (0.72, 0.50, 0.13), metallic=0.95, roughness=0.20)
    rimdark = material("MAT_BosoRimDark", (0.030, 0.031, 0.035), metallic=0.45, roughness=0.40)
    disc = material("MAT_BosoDisc", (0.42, 0.43, 0.46), metallic=0.90, roughness=0.34)
    caliper = material("MAT_BosoCaliper", (0.80, 0.30, 0.02), metallic=0.35, roughness=0.35)

    front_x, rear_x = 1.50, -1.38
    half_track = 0.90
    r_front, r_rear = 0.34, 0.36
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    table = BodyTable(BOSO_BODY)
    chassis = []

    # ---- body shell + wheel wells + bolted wide over-fenders ----------------
    sections = [(row[0], body_ring(*row[1:])) for row in BOSO_BODY]
    body = loft("B_Body", sections, paint, smooth_angle=60.0)
    cut_wheel_arches(body, [(anchor, r_front if "F" in name else r_rear) for name, anchor in anchors.items()])
    chassis.append(body)
    flare_wide = 1.55
    for name, anchor in anchors.items():
        r = r_front if "F" in name else r_rear
        for side in (1.0, -1.0):
            chassis.append(arch_flare(f"B_Arch{name[-2:]}_{side:+.0f}", anchor[0], anchor[2], r, side, table, paint,
                                      a0=-9.0, a1=189.0, steps=32, wide=flare_wide))
            # Chrome rivets around the bolt-on flare lip.
            for k in range(11):
                a = math.radians(8.0 + 164.0 * k / 10.0)
                rr = r + 0.100
                x = anchor[0] + rr * math.cos(a)
                z = anchor[2] + rr * math.sin(a)
                _, _, z_belt, _, _, _ = table.at(x)
                yw = table.side_y(x, min(max(z, 0.26), z_belt))
                chassis.append(cyl(f"B_Rivet{name[-2:]}_{side:+.0f}_{k}", 0.012, 0.024,
                                   (x, side * (yw + 0.074), z), chrome, axis="Y", verts=10))

    # ---- greenhouse: pillarless two-door coupe, paint/glass split -----------
    canopy_sections = []
    for x, wt, zt in BOSO_CANOPY:
        hb = table.at(x)[4] + 0.060
        zb = table.at(x)[2] - 0.075
        canopy_sections.append((x, canopy_ring(hb, wt, zb, zt)))

    def canopy_mat(c, _poly):
        wt = interp_rows(BOSO_CANOPY, c.x, 1)
        zt = interp_rows(BOSO_CANOPY, c.x, 2)
        zb = table.at(c.x)[2] - 0.075
        if c.z >= zt + 0.002:  # roof strip: windshield, painted roof, rear window
            return 1 if (c.x > 0.32 or c.x < -0.90) else 0
        if c.z > zt - 0.20 * (zt - zb):  # cant rail
            return 0
        if c.x >= 0.32:  # A-pillar
            return 0
        if c.x <= -0.92:  # C-pillar / sail panel
            return 0
        return 1  # door glass

    chassis.append(loft_multi("B_Canopy", canopy_sections, [paint, glass], canopy_mat, smooth_angle=52.0))

    # ---- long hood: panel, twin orange stripes, pins, cowl vent -------------
    hood_rows = []
    for i in range(15):
        x = 0.86 + (2.42 - 0.86) * i / 14.0
        row = []
        for j in range(11):
            y = -0.635 + 1.270 * j / 10.0
            row.append((x, y, table.surf_z(x, y) + 0.012))
        hood_rows.append(row)
    chassis.append(grid_shell("B_Hood", hood_rows, paint, thickness=0.020, bevel=0.006))
    for sy, y0, y1 in ((1.0, 0.050, 0.220), (-1.0, -0.220, -0.050)):
        rows = []
        for i in range(15):
            x = 0.865 + (2.415 - 0.865) * i / 14.0
            rows.append([(x, y0 + (y1 - y0) * j / 4.0, table.surf_z(x, y0 + (y1 - y0) * j / 4.0) + 0.027)
                         for j in range(5)])
        chassis.append(grid_shell(f"B_HoodStripe{sy:+.0f}", rows, accent, thickness=0.006, bevel=0.0))
    for side in (1.0, -1.0):
        for hx in (0.98, 2.26):
            zp = table.surf_z(hx, side * 0.52) + 0.026
            chassis.append(cyl(f"B_HoodPin_{side:+.0f}_{hx}", 0.022, 0.022, (hx, side * 0.52, zp), chrome, axis="Z", verts=14))
            chassis.append(cyl(f"B_HoodPinCore_{side:+.0f}_{hx}", 0.009, 0.026, (hx, side * 0.52, zp + 0.004), trim, axis="Z", verts=10))
    chassis.append(box("B_CowlVent", (0.055, 0.94, 0.016), (0.895, 0.0, table.surf_z(0.895, 0.0) + 0.006),
                       trim, bevel=0.008))

    # ---- front fascia: recessed grille, four round lamps, amber corners -----
    chassis.append(box("B_GrilleBack", (0.024, 1.300, 0.235), (2.650, 0.0, 0.605), trim, bevel=0.006))
    chassis.append(box("B_GrilleFrameTop", (0.028, 1.340, 0.018), (2.658, 0.0, 0.730), chrome, bevel=0.005))
    chassis.append(box("B_GrilleFrameBot", (0.028, 1.340, 0.018), (2.658, 0.0, 0.483), chrome, bevel=0.005))
    chassis.append(box("B_GrilleBarCenter", (0.014, 0.460, 0.014), (2.665, 0.0, 0.605), chrome, bevel=0.003))
    for side in (1.0, -1.0):
        for ly, lr in ((0.535, 0.088), (0.325, 0.070)):
            y = side * ly
            bpy.ops.mesh.primitive_torus_add(major_segments=36, minor_segments=10, major_radius=lr + 0.013, minor_radius=0.014,
                                             location=(2.664, y, 0.605), rotation=(0.0, PI / 2, 0.0))
            bez = bpy.context.active_object
            bez.name = f"B_LampBezel_{side:+.0f}_{ly}"
            chassis.append(_finish(bez, chrome, bevel=0.0, smooth_angle=50.0))
            chassis.append(cyl(f"B_LampLens_{side:+.0f}_{ly}", lr, 0.024, (2.662, y, 0.605), head, axis="X", verts=32))
            chassis.append(cyl(f"B_LampCore_{side:+.0f}_{ly}", lr * 0.50, 0.022, (2.676, y, 0.605), chrome, axis="X", verts=20))
        chassis.append(box(f"B_CornerLamp_{side:+.0f}", (0.034, 0.080, 0.100), (2.636, side * 0.700, 0.615), amber, bevel=0.010))
    # Front chin spoiler with orange end fins.
    chassis.append(box("B_Valance", (0.055, 1.56, 0.085), (2.560, 0.0, 0.350), trim, bevel=0.016))
    chassis.append(box("B_ChinSpoiler", (0.330, 1.74, 0.045), (2.560, 0.0, 0.232), trim, bevel=0.010,
                       rot=(0.0, math.radians(-5), 0.0)))
    for side in (1.0, -1.0):
        chassis.append(box(f"B_ChinFin_{side:+.0f}", (0.220, 0.030, 0.115), (2.500, side * 0.860, 0.255), accent, bevel=0.010))

    # ---- exposed oil cooler low in the nose --------------------------------
    chassis.append(box("B_CoolerCore", (0.050, 0.620, 0.170), (2.715, 0.0, 0.335), trim, bevel=0.006))
    for k in range(9):
        chassis.append(box(f"B_CoolerFin_{k}", (0.060, 0.620, 0.008), (2.718, 0.0, 0.264 + k * 0.0175), chrome, bevel=0.002))
    chassis.append(box("B_CoolerFrameTop", (0.066, 0.760, 0.016), (2.716, 0.0, 0.428), chrome, bevel=0.004))
    chassis.append(box("B_CoolerFrameBot", (0.066, 0.760, 0.016), (2.716, 0.0, 0.242), chrome, bevel=0.004))
    for side in (1.0, -1.0):
        chassis.append(box(f"B_CoolerTank_{side:+.0f}", (0.074, 0.060, 0.195), (2.716, side * 0.342, 0.335), chrome, bevel=0.010))
        hpts = [(2.700, side * 0.360, 0.350), (2.590, side * 0.362, 0.380), (2.480, side * 0.350, 0.445), (2.400, side * 0.345, 0.470)]
        chassis.append(tube_path(f"B_CoolerHose_{side:+.0f}", hpts, 0.022, trim, ring_n=10))

    # ---- front bumper sweep + side markers, trim, mirrors -------------------
    bpath = []
    for i in range(41):
        y = -0.93 + 1.86 * i / 40.0
        ay = abs(y)
        t = max(0.0, ay - 0.50) / 0.43
        bpath.append((2.655 - 0.28 * (t ** 2.2), y, 0.468))
    chassis.append(sweep_profile("B_FrontBumper", bpath, rounded_rect(0.072, 0.120, 0.030, segs=4), paint, smooth_angle=35.0))
    for side in (1.0, -1.0):
        chassis.append(box(f"B_BumperLamp_{side:+.0f}", (0.022, 0.110, 0.042), (2.688, side * 0.620, 0.468), amber, bevel=0.010))

    for side in (1.0, -1.0):
        # Door shut lines (single long coupe door).
        for sx in (0.620, -0.860):
            z_top_seam = table.at(sx)[2] - 0.012
            pts = [(sx, side * (table.side_y(sx, 0.300 + (z_top_seam - 0.300) * i / 14.0) + 0.0035),
                    0.300 + (z_top_seam - 0.300) * i / 14.0) for i in range(15)]
            chassis.append(tube_path(f"B_DoorSeam_{side:+.0f}_{sx}", pts, 0.0062, trim, ring_n=8))
        # Orange side stripe along the flank.
        pts = [(x, side * (table.side_y(x, 0.665) + 0.004), 0.665) for x in [(-1.78 + 2.60 * i / 22.0) for i in range(23)]]
        chassis.append(tube_path(f"B_SideStripe_{side:+.0f}", pts, 0.020, accent, ring_n=10))
        # Dark rocker skirt.
        pts = [(x, side * (table.side_y(x, 0.282) + 0.012), 0.282) for x in [(-0.96 + 1.92 * i / 14.0) for i in range(15)]]
        chassis.append(tube_path(f"B_Rocker_{side:+.0f}", pts, 0.028, trim, ring_n=10))
        # Handle.
        hy = table.side_y(-0.55, 0.805)
        chassis.append(box(f"B_HandleRecess_{side:+.0f}", (0.200, 0.030, 0.052), (-0.55, side * (hy + 0.004), 0.805), trim, bevel=0.012))
        chassis.append(box(f"B_Handle_{side:+.0f}", (0.160, 0.034, 0.034), (-0.55, side * (hy + 0.020), 0.808), chrome, bevel=0.012))
        # Side markers.
        chassis.append(box(f"B_MarkerFront_{side:+.0f}", (0.105, 0.028, 0.038),
                           (1.00, side * (table.side_y(1.00, 0.590) + 0.008), 0.590), amber, bevel=0.011))
        chassis.append(box(f"B_MarkerRear_{side:+.0f}", (0.105, 0.028, 0.038),
                           (-1.95, side * (table.side_y(-1.95, 0.640) + 0.008), 0.640), tail, bevel=0.011))
        # Chrome drip rail along the roof cant rail.
        rail = []
        for i in range(15):
            rx = 0.78 + (-1.54 - 0.78) * i / 14.0
            wt = interp_rows(BOSO_CANOPY, rx, 1)
            zt = interp_rows(BOSO_CANOPY, rx, 2)
            hb = table.at(rx)[4] + 0.060
            zb = table.at(rx)[2] - 0.075
            t = 0.86
            rail.append((rx, side * (hb + (wt - hb) * (t ** 0.85) + 0.004), zb + (zt - zb) * t))
        chassis.append(tube_path(f"B_DripRail_{side:+.0f}", rail, 0.0072, chrome, ring_n=8))
        # Chrome fender mirror on the front fender.
        fx = 1.78
        fy = side * 0.845
        fz = table.surf_z(fx, 0.845)
        chassis.append(tube_path(f"B_MirrorStalk_{side:+.0f}", [(fx, fy, fz - 0.02), (fx - 0.01, fy + side * 0.010, fz + 0.070),
                                                                 (fx - 0.04, fy + side * 0.028, fz + 0.135)], 0.016, chrome, ring_n=10))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0, location=(fx - 0.055, fy + side * 0.040, fz + 0.165))
        mh = bpy.context.active_object
        mh.name = f"B_MirrorHead_{side:+.0f}"
        mh.scale = (0.070, 0.086, 0.064)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        _finish(mh, chrome, bevel=0.0, smooth_angle=60.0)
        chassis.append(mh)
        chassis.append(cyl(f"B_MirrorGlass_{side:+.0f}", 0.052, 0.008, (fx - 0.120, fy + side * 0.040, fz + 0.165), glass, axis="X", verts=24))

    # ---- wipers + antenna ---------------------------------------------------
    for k, (wy, wx) in enumerate(((-0.06, 0.760), (0.26, 0.790))):
        pts = []
        for i in range(6):
            x = wx - 0.105 * i / 5.0
            y = wy + 0.44 * i / 5.0
            pts.append((x, y, boso_canopy_z(x, y) + 0.010))
        chassis.append(tube_path(f"B_Wiper_{k}", pts, 0.0065, trim, ring_n=8))
    chassis.append(box("B_TrunkSeamX", (0.010, 1.06, 0.008), (-1.62, 0.0, table.surf_z(-1.62, 0.0) + 0.004), trim, bevel=0.002))
    az = table.surf_z(-1.74, -0.66)
    chassis.append(tube_path("B_Antenna", [(-1.74, -0.66, az - 0.01), (-1.75, -0.66, az + 0.07), (-1.88, -0.67, az + 0.40)], 0.0045, chrome, ring_n=8))
    chassis.append(cyl("B_AntennaBase", 0.019, 0.028, (-1.74, -0.66, az + 0.006), chrome, axis="Z", verts=14))

    # ---- trunk: seams, fuel cap --------------------------------------------
    for side in (1.0, -1.0):
        pts = [(-1.62 + (-2.35 + 1.62) * i / 12.0, side * 0.545,
                table.surf_z(-1.62 + (-2.35 + 1.62) * i / 12.0, 0.545) + 0.004) for i in range(13)]
        chassis.append(tube_path(f"B_TrunkSeamSide{side:+.0f}", pts, 0.0062, trim, ring_n=8))
    for tx in (-1.62, -2.35):
        pts = [(tx, -0.545 + 1.090 * i / 12.0, table.surf_z(tx, -0.545 + 1.090 * i / 12.0) + 0.004) for i in range(13)]
        chassis.append(tube_path(f"B_TrunkSeamX_{tx}", pts, 0.0062, trim, ring_n=8))
    chassis.append(cyl("B_FuelCap", 0.060, 0.020, (-1.86, -0.38, table.surf_z(-1.86, -0.38) + 0.014), chrome, axis="Z", verts=28, bevel=0.006))
    chassis.append(cyl("B_FuelCapCore", 0.042, 0.024, (-1.86, -0.38, table.surf_z(-1.86, -0.38) + 0.016), trim, axis="Z", verts=24))

    # ---- rear fascia: tail panel, lamps, bumper, valance, diffuser ----------
    chassis.append(box("B_TailPanel", (0.024, 1.420, 0.200), (-2.385, 0.0, 0.680), trim, bevel=0.008))
    chassis.append(box("B_PlateRecess", (0.016, 0.340, 0.130), (-2.402, 0.0, 0.660), trim, bevel=0.008))
    for side in (1.0, -1.0):
        chassis.append(box(f"B_TailBezel_{side:+.0f}", (0.016, 0.330, 0.150), (-2.398, side * 0.510, 0.680), chrome, bevel=0.012))
        chassis.append(box(f"B_TailLamp_{side:+.0f}", (0.024, 0.290, 0.105), (-2.410, side * 0.525, 0.680), tail, bevel=0.010))
        chassis.append(box(f"B_TailAmber_{side:+.0f}", (0.022, 0.070, 0.095), (-2.412, side * 0.385, 0.680), amber, bevel=0.008))
    rpath = []
    for i in range(41):
        y = -0.92 + 1.84 * i / 40.0
        ay = abs(y)
        t = max(0.0, ay - 0.42) / 0.50
        rpath.append((-2.450 + 0.32 * (t ** 2.2), y, 0.430))
    chassis.append(sweep_profile("B_RearBumper", rpath, rounded_rect(0.072, 0.120, 0.030, segs=4), paint, smooth_angle=35.0))
    chassis.append(box("B_RearValance", (0.055, 1.34, 0.095), (-2.360, 0.0, 0.325), trim, bevel=0.016))
    for k in range(5):
        chassis.append(box(f"B_DiffuserFin_{k}", (0.160, 0.024, 0.095), (-2.430, -0.40 + k * 0.20, 0.300), trim, bevel=0.008))

    # ---- takeyari exhaust: mufflers, four tall vertical pipes, clamps -------
    cx = -2.300
    for side in (1.0, -1.0):
        chassis.append(cyl(f"B_Muffler_{side:+.0f}", 0.100, 0.460, (-2.055, side * 0.560, 0.235), chrome, axis="X", verts=24, bevel=0.012))
        for k, py in enumerate((0.440, 0.680)):
            chassis.append(tube_path(f"B_Takeyari_{side:+.0f}_{k}",
                                     [(cx + 0.06, side * py, 0.235), (cx, side * py, 0.440), (cx - 0.10, side * py, 1.360)],
                                     0.052, chrome, ring_n=20))
            chassis.append(cyl(f"B_PipeBore_{side:+.0f}_{k}", 0.038, 0.012, (cx - 0.10, side * py, 1.363), trim, axis="Z", verts=20))
            chassis.append(tube_path(f"B_PipeSleeve_{side:+.0f}_{k}", [(cx + 0.02, side * py, 0.300), (cx, side * py, 0.470)],
                                     0.064, chrome, ring_n=20))
        chassis.append(box(f"B_PipeClampLow_{side:+.0f}", (0.130, 0.360, 0.036), (-2.330, side * 0.560, 0.720), chrome, bevel=0.010))
        chassis.append(box(f"B_PipeClampHigh_{side:+.0f}", (0.130, 0.360, 0.036), (-2.362, side * 0.560, 1.080), chrome, bevel=0.010))

    # ---- giant GT wing above the trunk --------------------------------------
    for side in (1.0, -1.0):
        chassis.append(box(f"B_WingPylon_{side:+.0f}", (0.110, 0.050, 0.280), (-2.000, side * 0.460, 1.070), trim, bevel=0.012,
                           rot=(0.0, math.radians(-6), 0.0)))
    chassis.append(box("B_GiantWing", (0.440, 1.940, 0.045), (-1.960, 0.0, 1.230), paint, bevel=0.018,
                       rot=(0.0, math.radians(10), 0.0)))
    chassis.append(box("B_WingGurney", (0.028, 1.900, 0.055), (-2.180, 0.0, 1.282), accent, bevel=0.008,
                       rot=(0.0, math.radians(10), 0.0)))
    for side in (1.0, -1.0):
        chassis.append(box(f"B_WingEndplate_{side:+.0f}", (0.460, 0.036, 0.200), (-1.960, side * 0.975, 1.235), accent, bevel=0.014,
                           rot=(0.0, math.radians(10), 0.0)))

    # ---- wheels: deep-dish five-spoke ---------------------------------------
    wheel_specs = {}
    for wname, anchor in anchors.items():
        is_front = "F" in wname
        r = r_front if is_front else r_rear
        w = 0.30 if is_front else 0.35
        mats = (tire, rimplip, rimdark, disc, caliper, rim)
        wheel_specs[wname] = (anchor, make_deep_wheel(wname[:-2], anchor, r, w, mats, spokes=5))
    return "bosozoku", chassis, wheel_specs


# --------------------------------------------------------------------------- formula 1
def build_f1():
    """Open-wheel single seater: exposed wheels, halo, wings, floor and diffuser."""
    reset_scene()
    paint = material("MAT_F1Paint", (0.02, 0.28, 0.55), metallic=0.25, roughness=0.25,
                     coat=0.9, coat_roughness=0.05)
    accent = material("MAT_F1Accent", (0.95, 0.32, 0.03), metallic=0.30, roughness=0.26, coat=0.8, coat_roughness=0.06)
    carbon = material("MAT_F1Carbon", (0.018, 0.021, 0.027), metallic=0.30, roughness=0.42)
    floor_mat = material("MAT_F1Floor", (0.030, 0.033, 0.040), metallic=0.20, roughness=0.55)
    glass = material("MAT_F1Visor", (0.015, 0.030, 0.045), metallic=0.45, roughness=0.08)
    tire = material("MAT_F1Tire", (0.016, 0.017, 0.020), metallic=0.0, roughness=0.78)
    rim = material("MAT_F1Rim", (0.10, 0.11, 0.13), metallic=0.75, roughness=0.30)
    disc = material("MAT_F1Disc", (0.42, 0.43, 0.46), metallic=0.80, roughness=0.35)
    caliper = material("MAT_F1Caliper", (0.95, 0.28, 0.02), metallic=0.35, roughness=0.35)
    rain_light = material("MAT_F1RainLight", (1.0, 0.03, 0.03), metallic=0.0, roughness=0.20,
                          emission=(1.0, 0.02, 0.02), emission_strength=2.2)

    front_x, rear_x = 1.55, -1.55
    half_track = 0.95
    r_front, r_rear = 0.36, 0.38
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    chassis = []
    # Flat floor and diffuser.
    chassis.append(box("F1_Floor", (4.55, 1.35, 0.06), (0.05, 0.0, 0.18), floor_mat, bevel=0.01))
    chassis.append(box("F1_Diffuser", (0.72, 1.28, 0.06), (-2.38, 0.0, 0.28), carbon, bevel=0.01,
                       rot=(0.0, math.radians(18), 0.0)))
    for fi in range(-2, 3):
        chassis.append(box(f"F1_DiffuserFin_{fi}", (0.62, 0.025, 0.28), (-2.38, fi * 0.28, 0.42),
                           carbon, bevel=0.005, rot=(0.0, math.radians(18), 0.0)))
    # Narrow raised nose into the monocoque.
    chassis.append(loft("F1_Nose", [
        (2.62, ring(0.10, 0.42, 0.58, shoulder=0.75)),
        (2.30, ring(0.17, 0.36, 0.64, shoulder=0.80)),
        (1.80, ring(0.23, 0.34, 0.76, shoulder=0.82)),
        (1.25, ring(0.31, 0.32, 0.92, shoulder=0.84)),
        (0.55, ring(0.36, 0.30, 1.02, shoulder=0.86)),
        (-0.55, ring(0.38, 0.28, 1.04, shoulder=0.86)),
        (-1.45, ring(0.36, 0.30, 1.00, shoulder=0.84)),
        (-2.05, ring(0.28, 0.36, 0.92, shoulder=0.82)),
        (-2.35, ring(0.18, 0.42, 0.80, shoulder=0.78)),
    ], paint))
    # Sidepods with inlet openings.
    for sy in (-1.0, 1.0):
        chassis.append(box(f"F1_Sidepod_{sy}", (1.45, 0.42, 0.46), (-0.62, sy * 0.52, 0.55),
                           paint, bevel=0.06))
        chassis.append(box(f"F1_PodInlet_{sy}", (0.55, 0.06, 0.28), (-0.25, sy * 0.74, 0.58),
                           carbon, bevel=0.01))
        chassis.append(box(f"F1_Bargeboard_{sy}", (0.42, 0.035, 0.34), (0.58, sy * 0.68, 0.42),
                           carbon, bevel=0.005))
    # Cockpit opening, driver helmet/visor and headrest.
    chassis.append(box("F1_Cockpit", (1.05, 0.58, 0.10), (-0.25, 0.0, 1.03), carbon, bevel=0.03))
    chassis.append(cyl("F1_Helmet", 0.19, 0.24, (-0.42, 0.0, 1.08), accent, axis="Z", verts=24, bevel=0.02))
    chassis.append(box("F1_Visor", (0.20, 0.30, 0.08), (-0.30, 0.0, 1.13), glass, bevel=0.015,
                       rot=(0.0, math.radians(-12), 0.0)))
    chassis.append(box("F1_Headrest", (0.28, 0.46, 0.20), (-0.72, 0.0, 1.10), carbon, bevel=0.04))
    # Halo hoop + center/aft struts.
    chassis.append(torus("F1_Halo", 0.48, 0.045, (-0.30, 0.0, 1.18), paint,
                         scale=(1.40, 0.78, 0.62)))
    chassis.append(rod("F1_HaloFront", (0.38, 0.0, 1.18), (0.55, 0.0, 0.98), 0.035, paint))
    chassis.append(rod("F1_HaloAftL", (-0.62, 0.28, 1.16), (-0.82, 0.30, 0.98), 0.032, paint))
    chassis.append(rod("F1_HaloAftR", (-0.62, -0.28, 1.16), (-0.82, -0.30, 0.98), 0.032, paint))
    # Airbox and shark fin / engine cover spine.
    chassis.append(loft("F1_Airbox", [
        (0.05, ring(0.20, 1.08, 1.30, shoulder=0.72)),
        (-0.45, ring(0.22, 1.06, 1.38, shoulder=0.74)),
        (-0.95, ring(0.20, 1.02, 1.32, shoulder=0.74)),
    ], paint))
    chassis.append(box("F1_AirboxInlet", (0.18, 0.28, 0.14), (0.02, 0.0, 1.22), carbon, bevel=0.02))
    chassis.append(box("F1_SharkFin", (1.45, 0.035, 0.42), (-1.55, 0.0, 1.22), paint, bevel=0.01,
                       rot=(0.0, math.radians(7), 0.0)))
    # Multi-element front wing.
    chassis.append(box("F1_FrontWingMain", (0.38, 2.02, 0.045), (2.72, 0.0, 0.24), carbon, bevel=0.008,
                       rot=(0.0, math.radians(-8), 0.0)))
    chassis.append(box("F1_FrontWingFlap", (0.26, 1.92, 0.04), (2.60, 0.0, 0.36), paint, bevel=0.008,
                       rot=(0.0, math.radians(-18), 0.0)))
    for sy in (-1.02, 1.02):
        chassis.append(box(f"F1_FrontEndplate_{sy}", (0.48, 0.025, 0.24), (2.68, sy, 0.32),
                           accent, bevel=0.008))
    chassis.append(rod("F1_NosePylonL", (2.42, 0.09, 0.34), (2.30, 0.14, 0.62), 0.022, carbon))
    chassis.append(rod("F1_NosePylonR", (2.42, -0.09, 0.34), (2.30, -0.14, 0.62), 0.022, carbon))
    # Rear wing assembly.
    for sy in (-0.20, 0.20):
        chassis.append(rod(f"F1_RearPylon_{sy}", (-2.12, sy, 0.92), (-2.42, sy, 1.32), 0.035, carbon))
    chassis.append(box("F1_RearWingMain", (0.36, 1.08, 0.05), (-2.48, 0.0, 1.42), paint, bevel=0.01,
                       rot=(0.0, math.radians(20), 0.0)))
    chassis.append(box("F1_RearWingDRS", (0.24, 1.02, 0.045), (-2.63, 0.0, 1.58), accent, bevel=0.008,
                       rot=(0.0, math.radians(32), 0.0)))
    for sy in (-0.56, 0.56):
        chassis.append(box(f"F1_RearEndplate_{sy}", (0.58, 0.03, 0.42), (-2.52, sy, 1.48), carbon, bevel=0.01))
    chassis.append(box("F1_RainLight", (0.05, 0.16, 0.10), (-2.72, 0.0, 1.18), rain_light, bevel=0.01))
    # Suspension wishbones and steering/track rods.
    for name, (x, y, z) in anchors.items():
        r = r_front if "F" in name else r_rear
        side = 1.0 if y > 0 else -1.0
        in_x = x + (0.28 if x > 0 else -0.28)
        chassis.append(rod(f"F1_SuspUpper_{name}", (in_x, side * 0.30, z + 0.16), (x, y - side * 0.10, z + 0.12), 0.022, carbon))
        chassis.append(rod(f"F1_SuspLower_{name}", (in_x, side * 0.30, z - 0.16), (x, y - side * 0.10, z - 0.12), 0.022, carbon))
        chassis.append(rod(f"F1_SuspDiagonal_{name}", (x + (0.34 if x > 0 else -0.34), side * 0.32, z), (x, y - side * 0.10, z), 0.020, carbon))
    # Mirrors.
    for sy in (-1.0, 1.0):
        chassis.append(box(f"F1_Mirror_{sy}", (0.10, 0.16, 0.07), (0.52, sy * 0.52, 1.16), carbon, bevel=0.015))
        chassis.append(rod(f"F1_MirrorStalk_{sy}", (0.46, sy * 0.38, 1.12), (0.52, sy * 0.48, 1.16), 0.012, carbon))
    # Hard-surface aero/cockpit hardware: floor edge, plank, cameras, antenna, steering wheel.
    chassis.append(box("F1_FloorEdgeL", (3.70, 0.05, 0.10), (-0.25, 0.69, 0.20), accent, bevel=0.008))
    chassis.append(box("F1_FloorEdgeR", (3.70, 0.05, 0.10), (-0.25, -0.69, 0.20), accent, bevel=0.008))
    chassis.append(box("F1_Plank", (2.40, 0.34, 0.025), (-0.25, 0.0, 0.145), accent, bevel=0.004))
    for sy in (-1.0, 1.0):
        chassis.append(box(f"F1_NoseCamera_{sy}", (0.16, 0.07, 0.07), (1.86, sy * 0.20, 0.82), carbon, bevel=0.01))
        chassis.append(cyl(f"F1_CameraLens_{sy}", 0.022, 0.03, (1.95, sy * 0.20, 0.82), glass, axis="X", verts=14))
    chassis.append(box("F1_TCam", (0.16, 0.07, 0.07), (-0.42, 0.0, 1.42), accent, bevel=0.01))
    chassis.append(rod("F1_Pitot", (1.55, 0.0, 0.96), (1.82, 0.0, 1.08), 0.012, carbon))
    chassis.append(torus("F1_SteeringWheel", 0.16, 0.022, (-0.12, 0.0, 1.12), carbon,
                         scale=(0.45, 1.0, 1.0), rot=(0.0, math.radians(68), 0.0)))
    chassis.extend(fastener_row("F1_Floor", [(1.15, 0.70, 0.22), (0.35, 0.70, 0.22),
                                             (-0.75, 0.70, 0.22), (-1.75, 0.70, 0.22),
                                             (1.15, -0.70, 0.22), (0.35, -0.70, 0.22),
                                             (-0.75, -0.70, 0.22), (-1.75, -0.70, 0.22)], accent, radius=0.015))

    wheel_specs = {}
    for wname, anchor in anchors.items():
        r = r_front if "F" in wname else r_rear
        w = 0.30 if "F" in wname else 0.34
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, w,
                                                 (tire, rim, disc, caliper, accent), spokes=6, style="sport"))
    return "formula", chassis, wheel_specs


# --------------------------------------------------------------------------- hypercar
def build_hypercar():
    """Low carbon hypercar: wedge nose, teardrop canopy, active rear wing."""
    reset_scene()
    paint = material("MAT_HyperPaint", (0.62, 0.66, 0.70), metallic=0.65, roughness=0.22,
                     coat=1.0, coat_roughness=0.04)
    accent = material("MAT_HyperAccent", (0.85, 0.12, 0.05), metallic=0.30, roughness=0.26, coat=0.8, coat_roughness=0.06)
    carbon = material("MAT_HyperCarbon", (0.016, 0.019, 0.024), metallic=0.35, roughness=0.38)
    glass = material("MAT_HyperGlass", (0.018, 0.035, 0.055), metallic=0.25, roughness=0.06)
    head = material("MAT_HyperHeadlight", (0.92, 0.96, 1.0), metallic=0.0, roughness=0.10,
                    emission=(0.85, 0.92, 1.0), emission_strength=1.5)
    tail = material("MAT_HyperTailRed", (0.85, 0.02, 0.03), metallic=0.0, roughness=0.16,
                    emission=(1.0, 0.03, 0.03), emission_strength=1.8)
    tire = material("MAT_HyperTire", (0.018, 0.019, 0.022), metallic=0.0, roughness=0.82)
    rim = material("MAT_HyperRim", (0.22, 0.23, 0.26), metallic=0.88, roughness=0.22)
    disc = material("MAT_HyperDisc", (0.38, 0.39, 0.42), metallic=0.85, roughness=0.34)
    caliper = material("MAT_HyperCaliper", (0.90, 0.10, 0.04), metallic=0.35, roughness=0.32)

    front_x, rear_x = 1.48, -1.48
    half_track = 0.92
    r_front, r_rear = 0.35, 0.38
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    chassis = []
    # Very low, wide wedge body with broad rear haunches.
    chassis.append(loft("H_Body", [
        (2.42, ring(0.84, 0.16, 0.52, shoulder=0.86)),
        (2.20, ring(0.98, 0.14, 0.66, shoulder=0.90)),
        (1.48, ring(1.04, 0.14, 0.78, shoulder=0.92)),
        (0.55, ring(1.02, 0.14, 0.86, shoulder=0.90)),
        (-0.55, ring(1.05, 0.14, 0.92, shoulder=0.92)),
        (-1.48, ring(1.10, 0.14, 0.98, shoulder=0.94)),
        (-2.05, ring(1.04, 0.16, 0.96, shoulder=0.92)),
        (-2.42, ring(0.94, 0.22, 0.84, shoulder=0.88)),
    ], paint))
    # Teardrop canopy flowing into a long engine deck.
    chassis.append(loft("H_Canopy", [
        (0.86, [(0, 0.78), (0.68, 0.78), (0.56, 0.86), (-0.56, 0.86), (-0.68, 0.78)]),
        (0.35, [(0, 0.80), (0.72, 0.80), (0.58, 1.18), (-0.58, 1.18), (-0.72, 0.80)]),
        (-0.55, [(0, 0.86), (0.74, 0.86), (0.56, 1.20), (-0.56, 1.20), (-0.74, 0.86)]),
        (-1.45, [(0, 0.90), (0.76, 0.90), (0.58, 1.10), (-0.58, 1.10), (-0.76, 0.90)]),
        (-2.05, [(0, 0.92), (0.80, 0.92), (0.66, 0.98), (-0.66, 0.98), (-0.80, 0.92)]),
    ], glass))
    # Roof scoop / spine and engine-cover vents.
    chassis.append(box("H_RoofScoop", (0.62, 0.34, 0.10), (-0.18, 0.0, 1.22), paint, bevel=0.03))
    chassis.append(box("H_RoofScoopInlet", (0.08, 0.24, 0.06), (0.14, 0.0, 1.22), carbon, bevel=0.01))
    chassis.append(box("H_EngineSpine", (1.05, 0.22, 0.05), (-1.42, 0.0, 1.12), carbon, bevel=0.01))
    for sx in (-1.05, -1.45, -1.85):
        chassis.append(box(f"H_EngineVent_{sx}", (0.16, 0.52, 0.025), (sx, 0.0, 1.065), carbon, bevel=0.004))
    # Carbon front splitter, dive planes and slim LED lamps.
    chassis.append(box("H_Splitter", (0.34, 2.02, 0.055), (2.42, 0.0, 0.13), carbon, bevel=0.008))
    for sy in (-1.0, 1.0):
        chassis.append(box(f"H_DivePlane_{sy}", (0.24, 0.05, 0.10), (2.22, sy, 0.34), carbon,
                           bevel=0.008, rot=(0.0, 0.0, math.radians(10 * sy))))
        chassis.append(box(f"H_Headlight_{sy}", (0.07, 0.46, 0.07), (2.39, sy * 0.66, 0.56), head, bevel=0.012))
    chassis.append(box("H_FrontIntake", (0.07, 1.08, 0.16), (2.42, 0.0, 0.30), carbon, bevel=0.01))
    # Sculpted side intakes and sills.
    for sy in (-1.0, 1.0):
        chassis.append(box(f"H_SideIntake_{sy}", (0.78, 0.07, 0.34), (-0.72, sy * 1.03, 0.66),
                           carbon, bevel=0.02, rot=(0.0, math.radians(-8), 0.0)))
        chassis.append(box(f"H_Sill_{sy}", (2.35, 0.12, 0.10), (-0.05, sy * 1.04, 0.18), carbon, bevel=0.01))
        chassis.append(box(f"H_Mirror_{sy}", (0.16, 0.18, 0.08), (0.68, sy * 1.06, 0.98), paint, bevel=0.02))
    # Full-width rear light bar, center exhausts and aggressive diffuser.
    chassis.append(box("H_TailBar", (0.06, 1.72, 0.10), (-2.43, 0.0, 0.72), tail, bevel=0.01))
    chassis.append(box("H_RearPanel", (0.07, 1.88, 0.28), (-2.42, 0.0, 0.52), carbon, bevel=0.01))
    for i, sy in enumerate((-0.21, -0.07, 0.07, 0.21)):
        chassis.append(cyl(f"H_Exhaust_{i}", 0.052, 0.16, (-2.48, sy, 0.42), carbon, axis="X", verts=18))
    chassis.append(box("H_Diffuser", (0.66, 1.72, 0.06), (-2.32, 0.0, 0.20), carbon, bevel=0.01,
                       rot=(0.0, math.radians(16), 0.0)))
    for fi in range(-3, 4):
        chassis.append(box(f"H_DiffuserFin_{fi}", (0.58, 0.022, 0.26), (-2.32, fi * 0.24, 0.32),
                           carbon, bevel=0.004, rot=(0.0, math.radians(16), 0.0)))
    # Active-style rear wing on twin pylons.
    for sy in (-0.34, 0.34):
        chassis.append(rod(f"H_WingPylon_{sy}", (-2.08, sy, 0.92), (-2.30, sy, 1.18), 0.035, carbon))
    chassis.append(box("H_ActiveWing", (0.42, 1.72, 0.055), (-2.38, 0.0, 1.24), paint, bevel=0.012,
                       rot=(0.0, math.radians(16), 0.0)))
    chassis.append(box("H_WingStripe", (0.10, 1.68, 0.058), (-2.52, 0.0, 1.30), accent, bevel=0.004,
                       rot=(0.0, math.radians(16), 0.0)))
    for sy in (-0.88, 0.88):
        chassis.append(box(f"H_WingEndplate_{sy}", (0.50, 0.03, 0.22), (-2.38, sy, 1.24), carbon, bevel=0.01))
    add_road_car_details("H", chassis, anchors, carbon, carbon,
                         side_y=1.03, door_x=(0.45, -0.85), sill_z=0.35, shoulder_z=0.84,
                         hood_front=2.10, hood_rear=0.60, hood_z_front=0.70, hood_z_rear=0.89,
                         grille_x=2.46, grille_z=0.30, light_z=0.56,
                         fuel_x=-1.80, antenna_x=-1.70, antenna_z=1.17)
    chassis.extend(fastener_row("H_Splitter", [(2.48, -0.72, 0.13), (2.48, -0.36, 0.13),
                                               (2.48, 0.36, 0.13), (2.48, 0.72, 0.13)], accent, radius=0.016))

    cut_wheel_arches(chassis[0], [(anchor, r_front if "F" in name else r_rear)
                                  for name, anchor in anchors.items()])
    for name, anchor in anchors.items():
        r = r_front if "F" in name else r_rear
        chassis.append(arch_lip(f"H_Arch_{name}", anchor, r, 1.03 if anchor[1] > 0 else -1.03, carbon))

    wheel_specs = {}
    for wname, anchor in anchors.items():
        r = r_front if "F" in wname else r_rear
        w = 0.30 if "F" in wname else 0.36
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, w,
                                                 (tire, rim, disc, caliper, accent), spokes=7, style="sport"))
    return "hypercar", chassis, wheel_specs


BUILDERS = {
    "muscle": build_muscle,
    "sedan": build_sedan,
    "bosozoku": build_bosozoku,
    "formula": build_f1,
    "hypercar": build_hypercar,
}
ALIASES = {"f1": "formula"}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    targets = argv or ["muscle"]
    if "all" in targets:
        targets = list(BUILDERS.keys())
    preview_path = os.environ.get("CAR_PREVIEW")
    for key in targets:
        key = ALIASES.get(key, key)
        name, chassis, wheels = BUILDERS[key]()
        out = os.path.join(VEHICLES, name, "car.glb")
        if len(argv) > 1 and argv[0] != "all" and argv[1].lower().endswith(".glb"):
            out = os.path.abspath(argv[1])
        export_car(name, chassis, wheels, out)
        if preview_path:
            preview(name, preview_path.replace("{car}", name))


if __name__ == "__main__":
    main()
