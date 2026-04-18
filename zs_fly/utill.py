import cv2
from ultralytics import YOLO


def jian_and_save(image_path: str, model_path: str, output_image_path: str):
    """
    使用YOLO模型对单张图片进行目标检测，并打印详细信息，最后保存结果图。

    Args:
        image_path (str): 输入图片的路径.
        model_path (str): 训练好的YOLO模型权重文件 (.pt) 的路径.
        output_image_path (str): 保存标注后图片的目标路径.
    """
    # 加载预训练的YOLOv8模型
    model = YOLO(model_path)

    # 对指定图片进行预测
    # imgsz=1024 指定了推理时的图片尺寸
    results = model(image_path, imgsz=1024)

    # 获取模型所有类别的名称
    class_names = model.names
    print(f"模型加载的类别名称: {class_names}\n")

    # 遍历检测结果
    for result in results:
        # --- 打印检测框的详细信息 ---
        boxes = result.boxes  # 获取Boxes对象

        print("--- 开始检测 ---")
        if boxes is not None and len(boxes) > 0:
            # 遍历每一个检测到的边界框
            for i in range(len(boxes)):
                # 获取单个边界框
                box = boxes[i]

                # 获取种类ID (tensor -> int)
                cls_id = int(box.cls.item())
                # 使用ID查询对应的种类名称
                class_name = class_names[cls_id]

                # 获取置信度 (tensor -> float)
                confidence = float(box.conf.item())

                # 获取坐标 (tensor -> list)
                # 格式为 [x1, y1, x2, y2] (左上角, 右下角)
                coords = box.xyxy[0].tolist()

                print(f"检测到目标: {i + 1}")
                print(f"  种类信息: ID={cls_id}, 名称='{class_name}'")
                print(f"  置信度: {confidence:.4f}")  # 格式化为4位小数
                print(f"  坐标 (xyxy): {coords}\n")
        else:
            print("未检测到任何目标。")

        print("--- 检测结束 ---\n")

        # --- 保存结果图 ---
        # result.plot() 会返回一个带有检测框和标签的图像 (BGR格式的numpy数组)
        annotated_image = result.plot()

        # 使用OpenCV保存图像
        cv2.imwrite(output_image_path, annotated_image)
        print(f"结果图已成功保存至: {output_image_path}")


# --- 使用示例 ---
# 请替换为您自己的文件路径
input_image = '/home/siton02/crf/zs_fly/outtill/0013.png'
model_weights = '/home/siton02/crf/zs_fly/s2/weights/best.pt'
output_image = '/home/siton02/crf/zs_fly/result.png'  # 定义保存结果图的路径

# 调用函数
jian_and_save(input_image, model_weights, output_image)
