"""
Render pure-background images (objects a-j hidden) from both scenes.
24 images total: 12 yaw angles x 2 scenes, saved at 736x736.

Run:
    blender --background --python render_backgrounds.py
"""
import bpy
import math
import os
from mathutils import Vector

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BG_DIR = os.path.join(PROJECT_ROOT, "backgrounds")
os.makedirs(BG_DIR, exist_ok=True)

BLEND_SCENES = {
    "airport": (os.path.join(PROJECT_ROOT, "机场起飞.blend"), 6),
    "runway":  (os.path.join(PROJECT_ROOT, "跑道起飞.blend"), 350),
}
OBJECT_NAMES  = list("abcdefghij")
YAW_ANGLES    = list(range(0, 360, 30))
ELEVATION_DEG = 60.0
RENDER_SIZE   = 736


def render_scene_backgrounds(blend_path, radius, scene_name):
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy.context.scene

    # ── Renderer settings ──
    try:
        scene.render.engine = 'BLENDER_EEVEE_NEXT'
    except TypeError:
        scene.render.engine = 'BLENDER_EEVEE'
    try:
        scene.eevee.use_gtao = True
        scene.eevee.gtao_distance = 5
    except AttributeError:
        pass  # Blender 5.x removed separate GTAO toggle
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.render.resolution_x = RENDER_SIZE
    scene.render.resolution_y = RENDER_SIZE
    scene.render.resolution_percentage = 100

    # ── Hide target objects ──
    for name in OBJECT_NAMES:
        obj = bpy.data.objects.get(name)
        if obj:
            obj.hide_render = True
            obj.hide_viewport = True

    # ── Camera ──
    cam_name = "BGRenderCam"
    cam = bpy.data.objects.get(cam_name)
    if not cam:
        cam_data = bpy.data.cameras.new(cam_name)
        cam = bpy.data.objects.new(cam_name, cam_data)
        bpy.context.collection.objects.link(cam)
    scene.camera = cam

    # Look-at center (from object 'a')
    target = bpy.data.objects.get('a')
    if target:
        bbox = [target.matrix_world @ Vector(c) for c in target.bound_box]
        center = sum(bbox, Vector()) / 8.0
    else:
        center = Vector((0, 0, 0))

    elev_rad = math.radians(ELEVATION_DEG)

    for i, yaw_deg in enumerate(YAW_ANGLES):
        yaw_rad = math.radians(yaw_deg)
        h = radius * math.cos(elev_rad)
        v = radius * math.sin(elev_rad)

        cam.location = (
            center.x + h * math.cos(yaw_rad),
            center.y + h * math.sin(yaw_rad),
            center.z + v,
        )
        cam.rotation_euler = (
            (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
        )

        out_path = os.path.join(BG_DIR, f"{scene_name}_{i:02d}.png")
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        print(f"  Saved {out_path}")


def main():
    for name, (blend, radius) in BLEND_SCENES.items():
        print(f"\n=== Rendering backgrounds: {name} ===")
        render_scene_backgrounds(blend, radius, name)
    print("\nDone — backgrounds ready.")


if __name__ == "__main__":
    main()
