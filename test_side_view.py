import tracker.number_pipeline as np_module
from tracker.number_pipeline import init_models, inference_top_down_pose_model, vis_pose_result
import cv2
import sys
import os
import numpy as np
import math

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def calculate_side_view(keypoints, person_bbox_width=None):
    """
    根据左右肩-髋向量相对于髋部连线垂直方向的角度，判断是否侧身

    原理：
    - 背面/正面：左右肩-髋向量都在垂线同一侧（同号）
    - 侧身：左右肩-髋向量分别在垂线两侧（异号）

    Args:
        keypoints: (17, 3), COCO关键点
        person_bbox_width: 行人bbox宽度（用于归一化肩宽，可选）

    Returns:
        is_side_view: bool
        angle_L: float, 左侧向量与垂线的角度（度）
        angle_R: float, 右侧向量与垂线的角度（度）
        shoulder_width: float
        confidence: float
    """

    # COCO 索引
    L_SH, R_SH = 5, 6
    L_HIP, R_HIP = 11, 12

    l_sh, r_sh = keypoints[L_SH], keypoints[R_SH]
    l_hip, r_hip = keypoints[L_HIP], keypoints[R_HIP]

    confs = [l_sh[2], r_sh[2], l_hip[2], r_hip[2]]
    confidence = min(confs)

    # 关键点置信度不足，直接返回
    if confidence < 0.3:
        return False, None, None, None, confidence

    # 1. 计算髋部连线向量
    hip_vector = np.array([r_hip[0] - l_hip[0], r_hip[1] - l_hip[1]])

    # 2. 计算髋部连线的垂直向量（逆时针旋转90度）
    # 原向量 (x, y) -> 垂直向量 (-y, x)
    perpendicular = np.array([-hip_vector[1], hip_vector[0]])

    # 归一化垂直向量
    perp_norm = perpendicular / (np.linalg.norm(perpendicular) + 1e-6)

    # 3. 计算左右肩-髋向量
    vL = np.array([l_sh[0] - l_hip[0], l_sh[1] - l_hip[1]])
    vR = np.array([r_sh[0] - r_hip[0], r_sh[1] - r_hip[1]])

    # 4. 计算左右向量与垂线的夹角（使用叉积判断方向）
    # 叉积 > 0: 逆时针（正角度）
    # 叉积 < 0: 顺时针（负角度）

    # 计算叉积（2D向量的叉积是标量）
    cross_L = perp_norm[0] * vL[1] - perp_norm[1] * vL[0]
    cross_R = perp_norm[0] * vR[1] - perp_norm[1] * vR[0]

    # 计算点积（用于计算角度大小）
    dot_L = np.dot(perp_norm, vL)
    dot_R = np.dot(perp_norm, vR)

    # 计算角度（带符号）
    angle_L = math.degrees(math.atan2(cross_L, dot_L))
    angle_R = math.degrees(math.atan2(cross_R, dot_R))

    # 5. 肩宽
    shoulder_width = abs(r_sh[0] - l_sh[0])

    # 可选：归一化肩宽
    if person_bbox_width is not None and person_bbox_width > 0:
        shoulder_width_norm = shoulder_width / person_bbox_width
    else:
        shoulder_width_norm = shoulder_width

    # === 判定逻辑 ===
    # 侧身特征：
    # 1. 左右向量在垂线两侧（符号相反）
    opposite_sides = (angle_L * angle_R) < 0

    # 2. 两个角度的绝对值都不能太小（避免接近垂直的情况）
    significant_angles = abs(angle_L) > 10 and abs(angle_R) > 10

    # 3. 肩宽较窄（可选，增强判断）
    narrow_shoulder = shoulder_width_norm < 0.4 if person_bbox_width else shoulder_width < 70

    is_side_view = opposite_sides and significant_angles and narrow_shoulder

    return is_side_view, angle_L, angle_R, shoulder_width, confidence


def main():
    # 输入输出路径
    img_path = "/home/soft/NAFNet/output/1/1_0.jpg"
    save_path = "/home/soft/Deep-EIoU-main/output/1_0_side_view_analysis.jpg"

    # 确保输出目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"Processing image: {img_path}")

    if not os.path.exists(img_path):
        print(f"Error: File {img_path} not found!")
        return

    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Failed to load image from {img_path}")
        return

    print("Initializing models...")
    init_models()
    pose_model = np_module.POSE_MODEL

    if pose_model is None:
        print("Error: Pose model failed to initialize.")
        return

    h, w = img.shape[:2]
    person_results = [{'bbox': [0, 0, w, h]}]

    print("Running pose estimation...")
    pose_results, returned_outputs = inference_top_down_pose_model(
        pose_model,
        img,
        person_results,
        format='xyxy'
    )

    # 分析是否侧身
    if pose_results:
        keypoints = pose_results[0]['keypoints']
        is_side, angle_L, angle_R, shoulder_width, conf = calculate_side_view(
            keypoints, person_bbox_width=w)

        print("\n" + "="*60)
        print("侧身分析结果:")
        print("="*60)
        print(f"是否侧身对着相机: {'是 ✓' if is_side else '否 ✗'}")
        if angle_L is not None:
            print(f"\n向量与髋部垂线的角度:")
            print(f"  左侧肩-髋向量: {angle_L:+.2f}°")
            print(f"  右侧肩-髋向量: {angle_R:+.2f}°")
            print(f"  符号是否相反: {(angle_L * angle_R) < 0}")
            print(f"\n肩膀宽度: {shoulder_width:.2f} 像素")
            print(f"肩宽/人体宽度比: {shoulder_width/w:.3f}")
            print(f"最小关键点置信度: {conf:.3f}")
            print(f"\n判断依据:")
            print(f"  - 向量在垂线两侧 (符号相反): {(angle_L * angle_R) < 0}")
            # print(
            #     f"  - 角度显著 (|角度| > 10°): L={abs(angle_L) > 10}, R={abs(angle_R) > 10}")
            # print(f"  - 肩膀较窄 (肩宽 < 70px): {shoulder_width < 70}")
        else:
            print("无法判断（关键点置信度过低）")
        print("="*60 + "\n")

    print("Visualizing results...")
    vis_img = vis_pose_result(
        pose_model,
        img,
        pose_results,
        kpt_score_thr=0.3,
        radius=4,
        thickness=2,
        show=False
    )

    # 在图像上添加额外的可视化
    if pose_results:
        keypoints = pose_results[0]['keypoints']
        is_side, angle_L, angle_R, shoulder_width, conf = calculate_side_view(
            keypoints, person_bbox_width=w)

        L_SH, R_SH = 5, 6
        L_HIP, R_HIP = 11, 12

        l_sh, r_sh = keypoints[L_SH], keypoints[R_SH]
        l_hip, r_hip = keypoints[L_HIP], keypoints[R_HIP]

        # 绘制髋部连线（白色）
        if l_hip[2] > 0.3 and r_hip[2] > 0.3:
            cv2.line(vis_img,
                     (int(l_hip[0]), int(l_hip[1])),
                     (int(r_hip[0]), int(r_hip[1])),
                     (255, 255, 255), 2)

            # 绘制髋部连线的垂直方向（绿色箭头）
            hip_center = ((l_hip[0] + r_hip[0])/2, (l_hip[1] + r_hip[1])/2)
            hip_vector = np.array([r_hip[0] - l_hip[0], r_hip[1] - l_hip[1]])
            perpendicular = np.array([-hip_vector[1], hip_vector[0]])
            perp_norm = perpendicular / (np.linalg.norm(perpendicular) + 1e-6)

            # 绘制垂线（长度为肩宽的1.5倍）
            line_length = shoulder_width * 1.5 if shoulder_width else 100
            perp_end = (int(hip_center[0] + perp_norm[0] * line_length),
                        int(hip_center[1] + perp_norm[1] * line_length))
            cv2.arrowedLine(vis_img,
                            (int(hip_center[0]), int(hip_center[1])),
                            perp_end,
                            (0, 255, 0), 2, tipLength=0.2)  # 绿色箭头（垂线方向）

        # 左侧肩-髋向量（蓝色）
        if l_sh[2] > 0.3 and l_hip[2] > 0.3:
            cv2.arrowedLine(vis_img,
                            (int(l_hip[0]), int(l_hip[1])),
                            (int(l_sh[0]), int(l_sh[1])),
                            (255, 0, 0), 3, tipLength=0.3)

        # 右侧肩-髋向量（红色）
        if r_sh[2] > 0.3 and r_hip[2] > 0.3:
            cv2.arrowedLine(vis_img,
                            (int(r_hip[0]), int(r_hip[1])),
                            (int(r_sh[0]), int(r_sh[1])),
                            (0, 0, 255), 3, tipLength=0.3)

        # 肩膀连线（黄色）
        if l_sh[2] > 0.3 and r_sh[2] > 0.3:
            cv2.line(vis_img,
                     (int(l_sh[0]), int(l_sh[1])),
                     (int(r_sh[0]), int(r_sh[1])),
                     (0, 255, 255), 2)

        # 添加文字标注
        text = "YES" if is_side else "NO"
        color = (0, 255, 0) if is_side else (0, 0, 255)
        cv2.putText(vis_img, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # if angle_L is not None:
            # cv2.putText(vis_img, f"L Angle: {angle_L:+.1f} deg", (10, 60),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            # cv2.putText(vis_img, f"R Angle: {angle_R:+.1f} deg", (10, 90),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            # cv2.putText(vis_img, f"Opposite: {(angle_L * angle_R) < 0}", (10, 120),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imwrite(save_path, vis_img)
    print(f"Saved visualized result to {save_path}")

    # Print keypoints for verification
    if pose_results:
        print("\n关键点坐标 (x, y, confidence):")
        print("-" * 60)
        keypoint_names = [
            "Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear",
            "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
            "L_Wrist", "R_Wrist", "L_Hip", "R_Hip",
            "L_Knee", "R_Knee", "L_Ankle", "R_Ankle"
        ]
        for i, (name, kpt) in enumerate(zip(keypoint_names, pose_results[0]['keypoints'])):
            print(
                f"{i:2d}. {name:12s}: ({kpt[0]:6.1f}, {kpt[1]:6.1f}, {kpt[2]:.3f})")


if __name__ == "__main__":
    main()
