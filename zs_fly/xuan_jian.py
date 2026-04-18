#!/usr/bin/env python3
# coding: utf-8
import os, math, shutil, datetime
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3,4"

import torch
import numpy as np
import cv2
import bpy
from PIL import Image
from mathutils import Vector
from ultralytics import YOLO
from torchmetrics.detection.mean_ap import MeanAveragePrecision

# ------------------------ 全局路径 ------------------------
OUTPUT_DIRECTORY  = "/home/siton02/crf/zs_fly/out_temp"       # 渲染 PNG
YOLO_RESULTS_DIR  = "/home/siton02/crf/zs_fly/yolo_results"   # 推理可视化
GT_LABEL_DIR      = "/home/siton02/crf/zs_fly/labels"         # 真值标签
BACKUP_ROOT       = "/home/siton02/crf/zs_fly/backup"         # ★新增：所有备份放在这里
LABEL_PAD         = 3                                         # 前导零位数

# ---------------------------------------------------------
def _make_backup_dir() -> str:
    """以当前时间戳创建独立备份子目录，返回其绝对路径。"""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(BACKUP_ROOT, ts)
    os.makedirs(path, exist_ok=True)
    return path
# ---------------------------------------------------------

def render_overlay(
        blend_path: str,
        overlay_png: str,
        out_dir: str,
        cam_name: str = "RenderCam",
        object_names_to_texture=('a','b','c','d','e','f','g','h','i','j'),
        look_at_object_name: str = 'a',
        yaw_angles=(0,45,90,135,180,225,270,315),
        radius: float = None,
        elevation_angle_deg: float = 60.0,
        resolution=(2560,1440),
):
    """在单个 .blend 场景中渲染一组视角，返回 PNG 路径列表。"""
    os.makedirs(out_dir, exist_ok=True)
    existing = [int(fn[:-4]) for fn in os.listdir(out_dir)
                if fn.endswith(".png") and fn[:-4].isdigit()]
    idx = max(existing) + 1 if existing else 1   # PNG 起始编号

    # 自动半径
    if radius is None:
        if "机场起飞.blend" in blend_path:
            radius = 6
        elif "跑道起飞.blend" in blend_path:
            radius = 350
        else:
            radius = 10.0

    # 打开场景
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    scene = bpy.context.scene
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
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True

    # 相机
    cam = (bpy.data.objects.get(cam_name)
           or bpy.data.objects.new(cam_name, bpy.data.cameras.new(cam_name)))
    if cam.name not in bpy.context.collection.objects:
        bpy.context.collection.objects.link(cam)
    scene.camera = cam

    # 目标中心
    target_obj = bpy.data.objects.get(look_at_object_name)
    bbox_world = [target_obj.matrix_world @ Vector(c) for c in target_obj.bound_box]
    center = sum(bbox_world, Vector()) / 8.0

    # 纹理材质
    mat = (bpy.data.materials.get("OverlayMaterial")
           or bpy.data.materials.new("OverlayMaterial"))
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = bpy.data.images.load(overlay_png)
    tex_node.interpolation = 'Closest'
    tex_node.extension = 'CLIP'
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    out_mat = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out_mat.inputs["Surface"])
    mat.blend_method = 'BLEND'

    # 赋材质
    for name in object_names_to_texture:
        obj = bpy.data.objects.get(name)
        if obj:
            if not obj.data.materials:
                obj.data.materials.append(mat)
            else:
                obj.data.materials[0] = mat
            # 无 UV 时自动展开
            if not obj.data.uv_layers:
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode='EDIT')
                bpy.ops.uv.smart_project(angle_limit=66, island_margin=0.02)
                bpy.ops.object.mode_set(mode='OBJECT')

    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100

    elev_rad = math.radians(elevation_angle_deg)
    paths = []

    for yaw in yaw_angles:
        yaw_rad = math.radians(yaw)
        horiz, vert = radius * math.cos(elev_rad), radius * math.sin(elev_rad)
        cam.location = (
            center.x + horiz * math.cos(yaw_rad),
            center.y + horiz * math.sin(yaw_rad),
            center.z + vert
        )
        cam.rotation_euler = (center - cam.location).to_track_quat('-Z','Y').to_euler()
        fn = f"{idx:04d}.png"
        scene.render.filepath = os.path.join(out_dir, fn)
        bpy.ops.render.render(write_still=True, use_viewport=True)
        paths.append(os.path.abspath(scene.render.filepath))
        idx += 1

    return paths

# ------------------------ 主评估 ------------------------
def run_full_analysis(
        texture_path: str,
        yolo_model: YOLO,
        scenarios_config: list,
        shared_yaw_angles: tuple,
        shared_resolution: tuple,
        shared_elevation: float,
        overwrite_png: bool = True
):
    # ---------- ①：准备备份目录 ----------
    backup_dir = _make_backup_dir()
    shutil.copy2(texture_path, backup_dir)            # ♦ 备份传入纹理

    # ---------- ②：处理 PNG 覆盖逻辑 ----------
    if overwrite_png:
        for d in (OUTPUT_DIRECTORY, YOLO_RESULTS_DIR):
            if os.path.isdir(d):
                shutil.rmtree(d)
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
    os.makedirs(YOLO_RESULTS_DIR, exist_ok=True)

    viz_existing = [int(f[:-4]) for f in os.listdir(YOLO_RESULTS_DIR)
                    if f.endswith('.png') and f[:-4].isdigit()]
    viz_idx = max(viz_existing) + 1 if viz_existing else 1

    label_idx = 1
    preds_all, targets_all = [], []
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox')

    for scen in scenarios_config:
        rendered = render_overlay(
            blend_path=scen["blend_file"],
            overlay_png=texture_path,
            out_dir=OUTPUT_DIRECTORY,
            yaw_angles=shared_yaw_angles,
            elevation_angle_deg=shared_elevation,
            resolution=shared_resolution,
            radius=scen.get("radius")
        )

        # ♦ 备份渲染结果
        for png in rendered:
            shutil.copy2(png, backup_dir)

        for img_path in rendered:
            # -------- 推理 --------
            res = yolo_model(img_path, imgsz=736, verbose=False)[0]

            pred_dict = {
                "boxes":  res.boxes.xyxy.cpu() if len(res.boxes) else torch.zeros((0,4)),
                "scores": res.boxes.conf.cpu()  if len(res.boxes) else torch.zeros(0),
                "labels": res.boxes.cls.to(torch.int64).cpu() if len(res.boxes) else torch.zeros(0, dtype=torch.int64)
            }
            preds_all.append(pred_dict)

            # -------- 保存可视化 --------
            viz_path = os.path.join(YOLO_RESULTS_DIR, f"{viz_idx:04d}.png")
            cv2.imwrite(viz_path, res.plot())
            shutil.copy2(viz_path, backup_dir)        # ♦ 备份可视化 PNG
            viz_idx += 1

            # -------- 真值 --------
            label_file = os.path.join(GT_LABEL_DIR, f"{label_idx:0{LABEL_PAD}d}.txt")
            label_idx += 1

            gt_boxes, gt_labels = [], []
            if os.path.isfile(label_file):
                h, w = res.orig_shape
                with open(label_file) as lf:
                    for line in lf:
                        cls, xc, yc, bw, bh = map(float, line.split())
                        x1 = (xc - bw/2) * w
                        y1 = (yc - bh/2) * h
                        x2 = (xc + bw/2) * w
                        y2 = (yc + bh/2) * h
                        gt_boxes.append([x1,y1,x2,y2])
                        gt_labels.append(int(cls))

            targets_all.append({
                "boxes":  torch.tensor(gt_boxes, dtype=torch.float32),
                "labels": torch.tensor(gt_labels, dtype=torch.int64)
            })

    metric.update(preds_all, targets_all)
    return float(metric.compute()['map'].item())


# ------------------------ 外部接口 ------------------------
def get_texture_evaluation_score(texture_path: str,
                                 overwrite_png: bool = True) -> float:
    YOLO_MODEL_PATH   = "/home/siton02/crf/zs_fly/s2/weights/best.pt"
    SHARED_YAW_ANGLES = (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330)
    SHARED_RESOLUTION = (1280, 1280)
    SHARED_ELEVATION  = 60.0
    SCENARIOS = [
        {"name": "机场起飞场景", "blend_file": "/home/siton02/crf/zs_fly/机场起飞.blend", "radius": 6},
        {"name": "跑道起飞场景", "blend_file": "/home/siton02/crf/zs_fly/跑道起飞.blend", "radius": 350},
    ]

    try:
        model = YOLO(YOLO_MODEL_PATH)
    except Exception as e:
        print(f"[ERROR] 加载 YOLO 模型失败: {e}")
        return 0.0

    score = run_full_analysis(
        texture_path, model,
        SCENARIOS, SHARED_YAW_ANGLES,
        SHARED_RESOLUTION, SHARED_ELEVATION,
        overwrite_png
    )
    print(f"\nFinal mAP score for texture \"{os.path.basename(texture_path)}\": {score:.4f}")
    return score


# # ------------------------ 示例 ------------------------
if __name__ == '__main__':
    from PIL import Image

    # 设置图片大小（宽，高）
    width, height = 800, 600

    # 创建一张空白的透明图片（RGBA模式，0表示完全透明）
    image = Image.new('RGBA', (width, height), (0, 0, 0, 0))

    # 保存为png文件
    image.save('empty_image.png')

    test_texture_path = "empty_image.png"
    # if not os.path.exists(test_texture_path):
    #     print(f"纹理文件不存在，已生成空白测试纹理: {test_texture_path}")
    #     os.makedirs(os.path.dirname(test_texture_path), exist_ok=True)
    #     Image.new('RGB', (128, 128), color='white').save(test_texture_path)

    print("开始评估… (overwrite_png=False 表示累加，不覆盖)")
    map_score = get_texture_evaluation_score(
        texture_path=test_texture_path,
        overwrite_png=True        # ← 按需切换
    )
    print("\n=============================================")
    print(f"最终评估分数 (mAP@0.5:0.95): {map_score}")
    print("=============================================")
