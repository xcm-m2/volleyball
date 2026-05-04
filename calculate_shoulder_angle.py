import cv2
import sys
import os
import numpy as np
import math

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracker.number_pipeline import init_models, inference_top_down_pose_model, vis_pose_result
import tracker.number_pipeline as np_module

def calculate_shoulder_angle(keypoints):
    """
    计算肩部角度，判断是否背对摄像机
    
    Args:
        keypoints: shape (17, 3), COCO格式关键点
        
    Returns:
        is_back_facing: bool, 是否背对摄像机
        shoulder_angle: float, 肩膀连线与水平线的角度（度）
        shoulder_width: float, 肩膀宽度（像素）
        confidence: float, 判断的置信度
    """
    # COCO关键点索引
    L_SHOULDER = 5  # 左肩
    R_SHOULDER = 6  # 右肩
    
    # 获取左右肩的坐标和置信度
    l_sh = keypoints[L_SHOULDER]  # [x, y, conf]
    r_sh = keypoints[R_SHOULDER]
    
    l_conf = l_sh[2]
    r_conf = r_sh[2]
    
    # 如果置信度太低，无法判断
    if l_conf < 0.3 or r_conf < 0.3:
        return False, None, None, min(l_conf, r_conf)
    
    # 计算肩膀宽度（水平距离）
    shoulder_width = abs(r_sh[0] - l_sh[0])
    
    # 计算肩膀连线与水平线的角度
    dx = r_sh[0] - l_sh[0]
    dy = r_sh[1] - l_sh[1]
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    
    # 归一化角度到 [-90, 90]
    if angle_deg > 90:
        angle_deg = angle_deg - 180
    elif angle_deg < -90:
        angle_deg = angle_deg + 180
    
    # 判断是否背对摄像机的条件：
    # 1. 肩膀宽度足够大（说明肩膀展开）
    # 2. 角度接近水平（-30° 到 30° 之间）
    # 3. 置信度足够高
    
    is_horizontal = abs(angle_deg) < 30  # 角度接近水平
    is_wide_enough = shoulder_width > 50  # 肩膀宽度阈值，可根据实际调整
    avg_confidence = (l_conf + r_conf) / 2
    
    is_back_facing = is_horizontal and is_wide_enough and avg_confidence > 0.5
    
    return is_back_facing, angle_deg, shoulder_width, avg_confidence


def main():
    # Paths provided by user
    img_path = "/home/soft/NAFNet/output/2/2_32.jpg"
    save_path = "/home/soft/Deep-EIoU-main/Deep-EIoU/test-person-pose.jpg"

    print(f"Processing image: {img_path}")
    
    if not os.path.exists(img_path):
        print(f"Warning: File {img_path} not found (if running locally, this is expected).")
    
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
    
    # 分析肩部角度
    if pose_results:
        keypoints = pose_results[0]['keypoints']
        is_back, angle, width, conf = calculate_shoulder_angle(keypoints)
        
        print("\n" + "="*50)
        print("肩部分析结果:")
        print("="*50)
        print(f"是否背对摄像机: {'是 ✓' if is_back else '否 ✗'}")
        if angle is not None:
            print(f"肩膀角度: {angle:.2f}°")
            print(f"肩膀宽度: {width:.2f} 像素")
            print(f"平均置信度: {conf:.3f}")
        else:
            print("无法判断（关键点置信度过低）")
        print("="*50 + "\n")
    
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
    
    # 在图像上添加判断结果
    if pose_results:
        keypoints = pose_results[0]['keypoints']
        is_back, angle, width, conf = calculate_shoulder_angle(keypoints)
        
        # 绘制肩膀连线
        L_SHOULDER = 5
        R_SHOULDER = 6
        l_sh = keypoints[L_SHOULDER]
        r_sh = keypoints[R_SHOULDER]
        
        if l_sh[2] > 0.3 and r_sh[2] > 0.3:
            cv2.line(vis_img, 
                    (int(l_sh[0]), int(l_sh[1])), 
                    (int(r_sh[0]), int(r_sh[1])), 
                    (0, 255, 255), 3)  # 黄色线
        
        # 添加文字标注
        text = "Back Facing: YES" if is_back else "Back Facing: NO"
        color = (0, 255, 0) if is_back else (0, 0, 255)  # 绿色/红色
        cv2.putText(vis_img, text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # if angle is not None:
        #     cv2.putText(vis_img, f"Angle: {angle:.1f} deg", (10, 60), 
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
        final_save_path = save_path
        if pose_results and angle is not None:
            base_dir = os.path.dirname(save_path)
            base_name = os.path.basename(save_path)
            name, ext = os.path.splitext(base_name)
            final_save_path = os.path.join(base_dir, f"{name}_angle_{angle:.1f}{ext}")

        cv2.imwrite(final_save_path, vis_img)
        print(f"Saved visualized result to {final_save_path}")
    
    # Print keypoints for verification
    if pose_results:
        print("\nKeypoints detected:")
        print(pose_results[0]['keypoints'])

if __name__ == "__main__":
    main()