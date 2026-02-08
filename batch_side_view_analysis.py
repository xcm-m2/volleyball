#!/usr/bin/env python3
"""
批量处理图片进行侧身分析
保持原有文件夹结构输出结果
"""
from tracker.number_pipeline import init_models, inference_top_down_pose_model, vis_pose_result
import tracker.number_pipeline as np_module
import os
import sys
import cv2
import numpy as np
import math
from pathlib import Path
from tqdm import tqdm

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
        angle_L: 左侧肩-髋向量与垂线的角度
        angle_R: 右侧肩-髋向量与垂线的角度
        shoulder_width: 肩宽（像素）
        hip_width: 髋宽（像素）
        shoulder_hip_ratio: 肩宽/髋宽比例
        confidence: 关键点置信度
    """
    L_SH, R_SH = 5, 6
    L_HIP, R_HIP = 11, 12

    l_sh, r_sh = keypoints[L_SH], keypoints[R_SH]
    l_hip, r_hip = keypoints[L_HIP], keypoints[R_HIP]

    # 检查关键点置信度
    confidence = min(l_sh[2], r_sh[2], l_hip[2], r_hip[2])
    if confidence < 0.3:
        return None, None, None, None, None, None, confidence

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

    # 5. 计算肩宽和髋宽
    shoulder_width = abs(r_sh[0] - l_sh[0])
    hip_width = abs(r_hip[0] - l_hip[0])
    
    # 计算肩宽/髋宽比例
    shoulder_hip_ratio = shoulder_width / (hip_width + 1e-6)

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

    return is_side_view, angle_L, angle_R, shoulder_width, hip_width, shoulder_hip_ratio, confidence

def visualize_side_view(img, pose_results, is_side, angle_L, angle_R, shoulder_width, hip_width, shoulder_hip_ratio):
    """
    在图像上可视化侧身分析结果
    """
    vis_img = vis_pose_result(
        np_module.POSE_MODEL,
        img,
        pose_results,
        dataset='TopDownCocoDataset',
        kpt_score_thr=0.3,
        radius=4,
        thickness=1,
        show=False
    )

    if pose_results:
        keypoints = pose_results[0]['keypoints']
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
                            (0, 255, 0), 2, tipLength=0.2)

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
        
        # 添加肩宽/髋宽比例信息
        if shoulder_hip_ratio is not None:
            ratio_text = f"{shoulder_hip_ratio:.2f}"
            cv2.putText(vis_img, ratio_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return vis_img

def process_single_image(img_path, save_path, pose_model):
    """
    处理单张图片
    """
    img = cv2.imread(img_path)
    if img is None:
        return None

    h, w = img.shape[:2]
    person_results = [{'bbox': [0, 0, w, h]}]

    # 姿态估计
    pose_results, returned_outputs = inference_top_down_pose_model(
        pose_model,
        img,
        person_results,
        bbox_thr=None,
        format='xyxy'
    )

    # 分析侧身
    result = {
        'image_path': img_path,
        'is_side_view': None,
        'angle_L': None,
        'angle_R': None,
        'shoulder_width': None,
        'hip_width': None,
        'shoulder_hip_ratio': None,
        'confidence': None
    }

    if pose_results:
        keypoints = pose_results[0]['keypoints']
        is_side, angle_L, angle_R, shoulder_width, hip_width, shoulder_hip_ratio, conf = calculate_side_view(
            keypoints, person_bbox_width=w)

        result['is_side_view'] = is_side
        result['angle_L'] = angle_L
        result['angle_R'] = angle_R
        result['shoulder_width'] = shoulder_width
        result['hip_width'] = hip_width
        result['shoulder_hip_ratio'] = shoulder_hip_ratio
        result['confidence'] = conf

        # 可视化并保存
        vis_img = visualize_side_view(
            img, pose_results, is_side, angle_L, angle_R, shoulder_width, hip_width, shoulder_hip_ratio)
        cv2.imwrite(save_path, vis_img)

    return result

def batch_process(input_root, output_root):
    """
    批量处理所有图片
    """
    input_root = Path(input_root)
    output_root = Path(output_root)

    # 初始化模型
    print("初始化姿态估计模型...")
    init_models()
    pose_model = np_module.POSE_MODEL

    if pose_model is None:
        print("错误：姿态估计模型初始化失败")
        return

    # 收集所有图片
    image_files = []
    for subfolder in sorted(input_root.iterdir()):
        if subfolder.is_dir():
            for img_file in sorted(subfolder.glob('*.jpg')):
                image_files.append(img_file)

    print(f"找到 {len(image_files)} 张图片需要处理")

    # 处理所有图片
    results = []
    for img_path in tqdm(image_files, desc="处理图片"):
        # 构建输出路径（保持文件夹结构）
        relative_path = img_path.relative_to(input_root)
        save_path = output_root / relative_path

        # 创建输出目录
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # 处理图片
        result = process_single_image(
            str(img_path), str(save_path), pose_model)
        if result:
            results.append(result)

    # 保存统计结果
    summary_path = output_root / 'side_view_summary.txt'
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"侧身分析统计报告\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"总图片数: {len(results)}\n")

        side_count = sum(1 for r in results if r['is_side_view'] is True)
        non_side_count = sum(1 for r in results if r['is_side_view'] is False)
        unknown_count = sum(1 for r in results if r['is_side_view'] is None)

        f.write(f"侧身图片: {side_count} ({side_count/len(results)*100:.1f}%)\n")
        f.write(
            f"非侧身图片: {non_side_count} ({non_side_count/len(results)*100:.1f}%)\n")
        f.write(
            f"无法判断: {unknown_count} ({unknown_count/len(results)*100:.1f}%)\n\n")

        f.write(f"{'='*60}\n\n")
        f.write("详细结果:\n\n")

# 在 batch_process 函数中，修改保存统计结果的部分（约288-298行）
        for r in results:
            f.write(f"图片: {r['image_path']}\n")
            if r['is_side_view'] is not None:
                f.write(f"  侧身: {'是' if r['is_side_view'] else '否'}\n")
                f.write(f"  左侧角度: {r['angle_L']:+.1f}°\n")
                f.write(f"  右侧角度: {r['angle_R']:+.1f}°\n")
                f.write(f"  肩宽: {r['shoulder_width']:.1f}px\n")
                f.write(f"  髋宽: {r['hip_width']:.1f}px\n")
                f.write(f"  肩宽/髋宽比例: {r['shoulder_hip_ratio']:.3f}\n")
                f.write(f"  置信度: {r['confidence']:.3f}\n")
            else:
                f.write(f"  无法判断（关键点置信度过低）\n")
            f.write("\n")

    print(f"\n处理完成！")
    print(f"结果保存到: {output_root}")
    print(f"统计报告: {summary_path}")
    print(f"\n统计:")
    print(
        f"  侧身图片: {side_count}/{len(results)} ({side_count/len(results)*100:.1f}%)")
    print(
        f"  非侧身图片: {non_side_count}/{len(results)} ({non_side_count/len(results)*100:.1f}%)")
    print(
        f"  无法判断: {unknown_count}/{len(results)} ({unknown_count/len(results)*100:.1f}%)")


def main():
    input_root = "/home/soft/NAFNet/output"
    output_root = "/home/soft/Deep-EIoU-main/output"

    print(f"输入目录: {input_root}")
    print(f"输出目录: {output_root}")
    print()

    batch_process(input_root, output_root)


if __name__ == "__main__":
    main()
