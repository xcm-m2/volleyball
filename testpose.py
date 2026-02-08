import cv2
import sys
import os
import numpy as np
import math

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracker.number_pipeline import init_models, inference_top_down_pose_model, vis_pose_result
import tracker.number_pipeline as np_module

def main():
    # Paths provided by user
    img_path = "/home/soft/NAFNet/output/3/3_6.jpg"
    save_path = "/home/soft/Deep-EIoU-main/Deep-EIoU/test-person-pose.jpg"

    print(f"Processing image: {img_path}")
    
    # Check if file exists (Note: this check runs on the machine executing the script)
    # Since we are writing the script for the server, we assume the path exists there.
    if not os.path.exists(img_path):
        print(f"Warning: File {img_path} not found (if running locally, this is expected).")
        # For local testing purposes if the file doesn't exist, we can't proceed, 
        # but on server it should work.
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Failed to load image from {img_path}")
        return

    print("Initializing models...")
    init_models()
    # Access the global model initialized in number_pipeline
    pose_model = np_module.POSE_MODEL
    
    if pose_model is None:
        print("Error: Pose model failed to initialize.")
        return

    h, w = img.shape[:2]
    # Assume the entire image is the person bbox since it's a "task frame"
    person_results = [{'bbox': [0, 0, w, h]}]
    
    print("Running pose estimation...")
    pose_results, returned_outputs = inference_top_down_pose_model(
        pose_model,
        img,
        person_results,
        format='xyxy'
    )
    
    print("Visualizing results...")
    # Visualize the pose results
    vis_img = vis_pose_result(
        pose_model,
        img,
        pose_results,
        kpt_score_thr=0.3,
        radius=4,
        thickness=2,
        show=False
    )
    
    cv2.imwrite(save_path, vis_img)
    print(f"Saved visualized result to {save_path}")
    
    # Print keypoints for verification
    if pose_results:
        print("Keypoints detected:")
        keypoints = pose_results[0]['keypoints']
        
        # COCO keypoint indices
        L_SHOULDER = 5
        R_SHOULDER = 6
        L_HIP = 11
        R_HIP = 12

        l_sh = keypoints[L_SHOULDER]
        r_sh = keypoints[R_SHOULDER]
        l_hip = keypoints[L_HIP]
        r_hip = keypoints[R_HIP]

        shoulder_width = np.sqrt((l_sh[0] - r_sh[0])**2 + (l_sh[1] - r_sh[1])**2)
        hip_width = np.sqrt((l_hip[0] - r_hip[0])**2 + (l_hip[1] - r_hip[1])**2)

        # 统计有效关键点个数
        valid_kpt_count = sum(1 for kpt in keypoints if kpt[2] > 0.3)

        print(f"分析图片: {img_path}")
        print("-" * 30)
        print(f"检测到的关键点个数 (conf > 0.3): {valid_kpt_count}")
        print("-" * 30)
        print(f"左肩坐标: ({l_sh[0]:.1f}, {l_sh[1]:.1f}), 置信度: {l_sh[2]:.2f}")
        print(f"右肩坐标: ({r_sh[0]:.1f}, {r_sh[1]:.1f}), 置信度: {r_sh[2]:.2f}")
        print(f"肩宽 (像素距离): {shoulder_width:.2f}")
        print("-" * 30)
        print(f"左髋坐标: ({l_hip[0]:.1f}, {l_hip[1]:.1f}), 置信度: {l_hip[2]:.2f}")
        print(f"右髋坐标: ({r_hip[0]:.1f}, {r_hip[1]:.1f}), 置信度: {r_hip[2]:.2f}")
        print(f"髋宽 (像素距离): {hip_width:.2f}")
        print("-" * 30)

if __name__ == "__main__":
    main()