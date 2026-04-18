"""
Export merged meshes (objects a-j) from Blender scenes to .obj files.

Run:
    blender --background --python export_meshes.py
"""
import bpy
import math
import os
import json
from mathutils import Vector

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MESH_DIR = os.path.join(PROJECT_ROOT, "meshes")
os.makedirs(MESH_DIR, exist_ok=True)

BLEND_FILES = {
    "airport": os.path.join(PROJECT_ROOT, "机场起飞.blend"),
    "runway":  os.path.join(PROJECT_ROOT, "跑道起飞.blend"),
}
OBJECT_NAMES = list("abcdefghij")


def export_scene(blend_path, out_obj_path, scene_name):
    """Open blend, select a-j, ensure UV, merge, export .obj, extract FOV."""
    bpy.ops.wm.open_mainfile(filepath=blend_path)

    # ── Deselect all ──
    bpy.ops.object.select_all(action='DESELECT')

    # ── Select target objects & ensure UV ──
    found = []
    for name in OBJECT_NAMES:
        obj = bpy.data.objects.get(name)
        if obj and obj.type == 'MESH':
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj

            if not obj.data.uv_layers:
                print(f"  Creating Smart UV for '{name}'...")
                bpy.ops.object.mode_set(mode='EDIT')
                bpy.ops.mesh.select_all(action='SELECT')
                bpy.ops.uv.smart_project(angle_limit=66, island_margin=0.02)
                bpy.ops.object.mode_set(mode='OBJECT')

            found.append(name)

    print(f"  Found {len(found)} mesh objects: {found}")

    # ── Merge into single mesh ──
    if len(found) >= 2:
        bpy.ops.object.join()
    print(f"  Merged into single object: {bpy.context.active_object.name}")

    # ── Export .obj (identity axes: Z-up, Y-forward = Blender native) ──
    try:
        # Blender 4.x
        bpy.ops.wm.obj_export(
            filepath=out_obj_path,
            export_selected_objects=True,
            export_uv=True,
            export_normals=True,
            export_materials=False,
            forward_axis='Y',
            up_axis='Z',
        )
    except AttributeError:
        # Blender 3.x fallback
        bpy.ops.export_scene.obj(
            filepath=out_obj_path,
            use_selection=True,
            use_normals=True,
            use_uvs=True,
            use_materials=False,
            axis_forward='Y',
            axis_up='Z',
        )
    print(f"  Exported: {out_obj_path}")

    # ── Extract camera FOV ──
    cam_data = next((c for c in bpy.data.cameras), None)
    fov_info = {}
    if cam_data:
        fov_info["fov_rad"] = cam_data.angle
        fov_info["fov_deg"] = math.degrees(cam_data.angle)
        fov_info["focal_length_mm"] = cam_data.lens
        fov_info["sensor_width_mm"] = cam_data.sensor_width
        print(f"  Camera FOV: {fov_info['fov_deg']:.1f} deg")

    # ── Mesh center (object 'a' or merged) ──
    active = bpy.context.active_object
    if active:
        bbox_world = [active.matrix_world @ Vector(c) for c in active.bound_box]
        center = sum(bbox_world, Vector()) / 8.0
        fov_info["center"] = [center.x, center.y, center.z]
        print(f"  Mesh center: ({center.x:.3f}, {center.y:.3f}, {center.z:.3f})")

    return fov_info


def main():
    all_meta = {}
    for scene_name, blend_path in BLEND_FILES.items():
        print(f"\n=== {scene_name} ===")
        out_path = os.path.join(MESH_DIR, f"{scene_name}_merged.obj")
        all_meta[scene_name] = export_scene(blend_path, out_path, scene_name)

    meta_path = os.path.join(MESH_DIR, "scene_meta.json")
    with open(meta_path, "w") as f:
        json.dump(all_meta, f, indent=2)
    print(f"\nMetadata → {meta_path}")


if __name__ == "__main__":
    main()
