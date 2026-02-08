import cv2
import os
import numpy as np
from mmpose.apis import inference_top_down_pose_model, init_pose_model, vis_pose_result
from ultralytics import YOLO


def main():
    # ================= 配置区域 =================
    # 请根据你的实际环境修改以下路径
    # 配置文件路径
    config_file = (
        "/home/soft/Deep-EIoU-main/Deep-EIoU/checkpoints/ViTPose_huge_coco_256x192.py"
    )
    # 权重文件路径
    checkpoint_file = "/home/soft/Deep-EIoU-main/Deep-EIoU/checkpoints/vitpose-h.pth"
    # YOLO 权重路径
    yolo_weights = "/home/soft/xcm/runs/detect/train10/weights/best.pt"

    # 测试图片路径 (这里我暂时写一个示例路径，请修改为你实际的图片路径)
    img_path = "/home/soft/Deep-EIoU-main/Deep-EIoU/test_person.jpg"

    # 输出结果路径
    out_file = "/home/soft/Deep-EIoU-main/Deep-EIoU/vis_result.jpg"

    device = "cuda:0"  # 或者 'cpu'
    # ===========================================

    # 1. 初始化模型
    print(f"Loading model from {config_file}...")
    try:
        pose_model = init_pose_model(config_file, checkpoint_file, device=device)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("请检查 config_file 和 checkpoint_file 路径是否正确。")
        return

    # 2. 读取图片
    if not os.path.exists(img_path):
        print(f"Error: Image not found at {img_path}")
        print("请在代码中修改 img_path 为真实存在的图片路径。")
        return

    img = cv2.imread(img_path)

    # 3. 准备人物检测框 (Bounding Box)
    # Top-Down 方法需要先知道人在哪里。
    # 我们这里简单粗暴地假设整张图就是一个人
    h, w, _ = img.shape

    # mmpose 需要的输入格式：list of dict, key 为 'bbox'
    # bbox 格式通常为 [x1, y1, x2, y2]
    person_results = [{"bbox": [0, 0, w, h]}]

    print("Inference...")
    # 4. 推理
    pose_results, returned_outputs = inference_top_down_pose_model(
        pose_model,
        img_path,  # 也可以直接传 numpy array: img
        person_results,
        bbox_thr=None,
        format="xyxy",
        dataset="TopDownCocoDataset",
    )

    # 5. 可视化
    print(f"Visualizing result to {out_file}...")
    vis_pose_result(
        pose_model,
        img_path,
        pose_results,
        dataset="TopDownCocoDataset",
        kpt_score_thr=0.3,  # 关键点置信度阈值
        radius=4,
        thickness=2,
        show=False,
        out_file=out_file,
    )

    # 6. 截取并保存背部区域
    print("Cropping back region...")
    if len(pose_results) > 0:
        back_bbox = get_back_bbox(pose_results[0], img)
        if back_bbox is not None:
            x1, y1, x2, y2 = back_bbox
            back_img = img[y1:y2, x1:x2]
            back_out_file = out_file.replace(".jpg", "_back.jpg")
            cv2.imwrite(back_out_file, back_img)
            print(f"Back region saved to {back_out_file}")
            print(f"Back bbox: {back_bbox}")

            # 7. 在背部区域使用 YOLO 检测号码
            print("Running YOLO on back region...")
            try:
                # 初始化 YOLO
                yolo_model = YOLO(yolo_weights)

                # 推理
                results = yolo_model(back_img)

                # 处理结果
                if len(results) > 0 and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    # 找到置信度最高的框
                    best_conf = -1
                    best_box = None

                    for box in boxes:
                        conf = float(box.conf)
                        if conf > best_conf:
                            best_conf = conf
                            best_box = (
                                box.xyxy[0].cpu().numpy()
                            )  # [x1, y1, x2, y2] relative to back_img

                    if best_box is not None:
                        bx1, by1, bx2, by2 = map(int, best_box)
                        # 简单的边界检查
                        h_b, w_b = back_img.shape[:2]
                        bx1 = max(0, bx1)
                        by1 = max(0, by1)
                        bx2 = min(w_b, bx2)
                        by2 = min(h_b, by2)

                        if bx2 > bx1 and by2 > by1:
                            number_img = back_img[by1:by2, bx1:bx2]
                            number_out_file = out_file.replace(".jpg", "_number.jpg")
                            cv2.imwrite(number_out_file, number_img)
                            print(f"Number region saved to {number_out_file}")
                            print(
                                f"Number bbox (relative to back): {best_box}, Conf: {best_conf:.2f}"
                            )
                        else:
                            print("Invalid number bbox dimensions.")
                    else:
                        print("No valid number box found.")
                else:
                    print("No objects detected by YOLO in back region.")

            except Exception as e:
                print(f"Error running YOLO: {e}")
                print(f"Please check if weight file exists: {yolo_weights}")

        else:
            print(
                "Could not detect valid back region (low confidence or invalid geometry)."
            )
    else:
        print("No pose results found.")

    print("Done!")


def get_back_bbox(pose_results, img):
    """
    pose_results: 单个人的 mmpose 结果
    return: [x1, y1, x2, y2] or None
    """

    keypoints = pose_results["keypoints"]  # (17, 3)

    # COCO index
    L_SH, R_SH = 5, 6
    L_HIP, R_HIP = 11, 12

    # 置信度过滤
    for idx in [L_SH, R_SH, L_HIP, R_HIP]:
        if keypoints[idx][2] < 0.3:
            print(f"Keypoint {idx} confidence too low: {keypoints[idx][2]}")
            return None

    l_sh, r_sh = keypoints[L_SH][:2], keypoints[R_SH][:2]
    l_hip, r_hip = keypoints[L_HIP][:2], keypoints[R_HIP][:2]

    shoulder_center = (l_sh + r_sh) / 2
    hip_center = (l_hip + r_hip) / 2

    torso_h = abs(hip_center[1] - shoulder_center[1])
    shoulder_w = abs(r_sh[0] - l_sh[0])

    # 这里采用的逻辑是：取肩部宽度的一定比例作为背部宽度，取肩部中心到臀部中心的一定范围作为背部高度
    # x1 = shoulder_center[0] - 0.35 * shoulder_w
    # x2 = shoulder_center[0] + 0.35 * shoulder_w
    # y1 = shoulder_center[1] + 0.15 * torso_h
    # y2 = hip_center[1] - 0.05 * torso_h

    x1 = l_sh[0]
    x2 = r_sh[0]
    y1 = l_sh[1]
    y2 = l_hip[1]
    # clip
    H, W = img.shape[:2]
    x1 = int(max(0, x1))
    y1 = int(max(0, y1))
    x2 = int(min(W - 1, x2))
    y2 = int(min(H - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


if __name__ == "__main__":
    main()
