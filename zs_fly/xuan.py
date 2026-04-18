import bpy
import math
import os
from mathutils import Vector


def render_overlay(
        blend_path: str,
        overlay_png: str,
        out_dir: str = "/home/siton02/crf/zs_fly/out",
        overwrite: bool = False,  # 新增参数：是否覆盖已有文件
        cam_name: str = "RenderCam",
        object_names_to_texture=('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j'),
        look_at_object_name: str = 'a',
        yaw_angles=(0, 45, 90, 135, 180, 225, 270, 315),
        radius: float = None,
        elevation_angle_deg: float = 60.0,
        resolution=(2560, 1440),
):
    """
    Renders an object with an overlay texture from multiple angles.

    :param blend_path: Path to the .blend file.
    :param overlay_png: Path to the overlay image texture.
    :param out_dir: Directory to save rendered images.
    :param overwrite: If True, overwrite existing images starting from index 1.
                      If False, find the next available index to avoid overwriting.
    :param cam_name: Name of the camera to be used or created.
    :param object_names_to_texture: A tuple of object names to apply the texture to.
    :param look_at_object_name: The name of the object the camera will always point at.
    :param yaw_angles: A tuple of angles (in degrees) to rotate the camera around the object.
    :param radius: The distance of the camera from the target. If None, it's determined automatically.
    :param elevation_angle_deg: The camera's elevation angle (in degrees).
    :param resolution: The output image resolution (width, height).
    """
    # --- 1. Setup Environment ---
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # 根据 'overwrite' 参数决定起始文件索引
    if overwrite:
        print("Overwrite mode is enabled. Starting render index from 1.")
        next_idx = 1
    else:
        print("Overwrite mode is disabled. Finding next available render index.")
        existing_idx = [
            int(fn[:-4])
            for fn in os.listdir(out_dir)
            if fn.lower().endswith(".png") and fn[:-4].isdigit()
        ]
        next_idx = max(existing_idx) + 1 if existing_idx else 1
        print(f"Next available index is {next_idx}.")


    # --- Auto-determine radius based on blend file name if not provided ---
    if radius is None:
        print("Radius not provided, attempting to determine from filename...")
        if "机场起飞.blend" in blend_path:
            radius = 6
            print(f"Detected '机场起飞.blend', setting radius to {radius}.")
        elif "跑道起飞.blend" in blend_path:
            radius = 350
            print(f"Detected '跑道起飞.blend', setting radius to {radius}.")
        else:
            radius = 10.0
            print(f"Warning: Could not determine radius from filename. Using default value: {radius}")

    # Open the specified Blender file
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy.context.scene

    # --- 2. Setup Renderer to EEVEE ---
    print("Switching render engine to EEVEE.")
    scene.render.engine = 'BLENDER_EEVEE_NEXT'
    scene.eevee.use_gtao = True
    scene.eevee.gtao_distance = 5
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True

    # --- 3. Setup Camera ---
    cam = bpy.data.objects.get(cam_name)
    if not cam:
        cam_data = bpy.data.cameras.new(cam_name)
        cam = bpy.data.objects.new(cam_name, cam_data)
        bpy.context.collection.objects.link(cam)
    scene.camera = cam

    # --- 4. Define Camera Target ---
    target_obj = bpy.data.objects.get(look_at_object_name)
    if not target_obj:
        raise RuntimeError(f"Could not find the target object named '{look_at_object_name}' in the scene.")

    bbox_world = [target_obj.matrix_world @ Vector(corner) for corner in target_obj.bound_box]
    center = sum(bbox_world, Vector()) / 8.0

    # --- 5. Setup Material and Texture ---
    # (这部分代码没有变化，保持原样)
    mat_name = "OverlayMaterial"
    mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = bpy.data.images.load(overlay_png)
    tex_node.interpolation = 'Closest'
    tex_node.extension = 'CLIP'
    bsdf_node = nt.nodes.new("ShaderNodeBsdfPrincipled")
    output_node = nt.nodes.new("ShaderNodeOutputMaterial")

    nt.links.new(tex_node.outputs["Color"], bsdf_node.inputs["Base Color"])
    nt.links.new(tex_node.outputs["Alpha"], bsdf_node.inputs["Alpha"])
    nt.links.new(bsdf_node.outputs["BSDF"], output_node.inputs["Surface"])
    mat.blend_method = 'BLEND'


    # --- 6. Apply Material to Objects ---
    # (这部分代码没有变化，保持原样)
    print(f"Applying material to objects: {', '.join(object_names_to_texture)}")
    for obj_name in object_names_to_texture:
        obj = bpy.data.objects.get(obj_name)
        if obj:
            if obj.data.materials:
                obj.data.materials[0] = mat
            else:
                obj.data.materials.append(mat)

            if not obj.data.uv_layers:
                print(f"Object '{obj_name}' has no UV map. Generating one with Smart UV Project.")
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode='EDIT')
                bpy.ops.uv.smart_project(angle_limit=66, island_margin=0.02)
                bpy.ops.object.mode_set(mode='OBJECT')
        else:
            print(f"Warning: Could not find object named '{obj_name}'. Skipping.")


    # --- 7. Render Loop ---
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    elevation_rad = math.radians(elevation_angle_deg)

    print(f"Starting render loop with {len(yaw_angles)} angles...")
    for yaw_deg in yaw_angles:
        yaw_rad = math.radians(yaw_deg)
        horizontal_dist = radius * math.cos(elevation_rad)
        vertical_dist = radius * math.sin(elevation_rad)

        cam.location.x = center.x + horizontal_dist * math.cos(yaw_rad)
        cam.location.y = center.y + horizontal_dist * math.sin(yaw_rad)
        cam.location.z = center.z + vertical_dist

        direction_vector = center - cam.location
        rot_quat = direction_vector.to_track_quat('-Z', 'Y')
        cam.rotation_euler = rot_quat.to_euler()

        out_path = os.path.join(out_dir, f"{next_idx:04d}.png")
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        print(f"✔ Render saved to: {out_path}")
        next_idx += 1

    print("\nAll rendering tasks complete.")


# ----------------------------------------------------------------------
# Example of how to run this script.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # --- Shared Configuration ---
    texture_path = "/home/siton02/crf/zs_fly/random_block.png"
    output_directory = "/home/siton02/crf/zs_fly/outtill"
    shared_yaw_angles = (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330)
    shared_resolution = (1280, 1280)

    # --- SCENARIO 1: Airport Takeoff (With Overwrite) ---
    # 这将覆盖输出目录中从 0001.png 开始的任何现有文件
    print("--- Starting Scenario 1: Airport Takeoff (Overwrite Enabled) ---")
    airport_blend_file = "/home/siton02/crf/zs_fly/机场起飞.blend"
    render_overlay(
        blend_path=airport_blend_file,
        overlay_png=texture_path,
        out_dir=output_directory,
        overwrite=False,  # 设置为 True 来执行覆盖操作
        yaw_angles=shared_yaw_angles,
        elevation_angle_deg=60.0,
        resolution=shared_resolution
    )
    print("--- Scenario 1 Complete ---")

    # --- SCENARIO 2: Runway Takeoff (No Overwrite) ---
    # 这将从场景1之后继续编号，而不会覆盖任何文件
    print("\n--- Starting Scenario 2: Runway Takeoff (Overwrite Disabled) ---")
    runway_blend_file = "/home/siton02/crf/zs_fly/跑道起飞.blend"
    render_overlay(
        blend_path=runway_blend_file,
        overlay_png=texture_path,
        out_dir=output_directory,
        overwrite=False, # 设置为 False 或直接省略（因为 False 是默认值）
        yaw_angles=shared_yaw_angles,
        elevation_angle_deg=60.0,
        resolution=shared_resolution
    )
    print("--- Scenario 2 Complete ---")