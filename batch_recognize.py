import tracker.number_pipeline as np_module
from tracker.number_pipeline import (
    init_models,
    inference_top_down_pose_model,
    get_back_bbox,
    yolo_number_detector,
    call_parseq_sync
)
import os
import cv2
import sys
import shutil
from pathlib import Path
import traceback
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from number_pipeline


def process_images(input_root, back_output_root, number_output_root):
    print(f"Initializing models...")
    init_models()
    pose_model = np_module.POSE_MODEL
    print(f"Models initialized.")

    input_path = Path(input_root)
    back_output_path = Path(back_output_root)
    number_output_path = Path(number_output_root)

    print(f"Processing images from {input_path}...")
    
    skipped_images = []
    count = 0
    for root, dirs, files in os.walk(input_path):
        for file in files:
            if not file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue

            img_path = os.path.join(root, file)
            # Calculate relative path to maintain subdirectory structure
            rel_path = os.path.relpath(root, input_path)

            try:
                # Load image
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Warning: Could not read {img_path}")
                    continue

                h, w = img.shape[:2]

                # 1. Pose Estimation to get Back Crop
                # Input is person crop, so the "person box" is the whole image
                person_results = [{'bbox': [0, 0, w, h]}]

                pose_results, _ = inference_top_down_pose_model(
                    pose_model,
                    img,
                    person_results,
                    format='xyxy'
                )

                # Calculate hip width to detect side profile
                # L_HIP = 11, R_HIP = 12
                keypoints = pose_results[0]['keypoints']
                
                # 检查有效关键点数量 (conf > 0.3)
                valid_kpts_count = sum(1 for k in keypoints if k[2] > 0.3)
                if valid_kpts_count < 17:
                    print(f"[Skip] {file} -> Not enough keypoints ({valid_kpts_count} < 17)")
                    continue

                l_hip = keypoints[11]
                r_hip = keypoints[12]
                hip_width = np.sqrt((r_hip[0] - l_hip[0])**2 + (r_hip[1] - l_hip[1])**2)

                if hip_width < 10:
                    print(f"[Skip] {file} -> Severe side profile (hip_width: {hip_width:.2f} < 10)")
                    skipped_images.append(f"{file}\t{hip_width:.4f}")
                    continue

                back_bbox = get_back_bbox(pose_results[0], img)

                if back_bbox:
                    bx1, by1, bx2, by2 = back_bbox
                    back_img = img[by1:by2, bx1:bx2]

                    # Ensure valid back image
                    if back_img.size == 0:
                        continue

                    # Save Back Crop
                    curr_back_dir = back_output_path / rel_path
                    curr_back_dir.mkdir(parents=True, exist_ok=True)
                    back_save_path = curr_back_dir / file
                    cv2.imwrite(str(back_save_path), back_img)

                    # 2. Number Detection on Back Crop
                    number_bbox = yolo_number_detector(back_img)

                    if number_bbox:
                        nx1, ny1, nx2, ny2 = number_bbox
                        number_img = back_img[ny1:ny2, nx1:nx2]

                        if number_img.size == 0:
                            continue

                        # 3. OCR Recognition
                        # Save temp file for OCR script
                        temp_ocr_path = number_output_path / "temp_ocr_process.jpg"
                        number_output_path.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(temp_ocr_path), number_img)

                        ocr_res = call_parseq_sync(str(temp_ocr_path))

                        text = "unknown"
                        conf = None
                        if ocr_res:
                            if isinstance(ocr_res, tuple):
                                text = ocr_res[0]
                                conf = ocr_res[1] if len(ocr_res) > 1 else None
                            else:
                                text = str(ocr_res).strip()

                        # 确保 text 不为空
                        if not text or text == "":
                            text = "unknown"

                        # Clean up text (remove illegal characters for filename)
                        text = "".join([c for c in text if c.isalnum()])

                        # 如果清理后为空，设置为 unknown
                        if not text:
                            text = "unknown"

                        # Save Number Crop with Result
                        curr_number_dir = number_output_path / rel_path
                        curr_number_dir.mkdir(parents=True, exist_ok=True)

                        file_stem = os.path.splitext(file)[0]
                        # 在文件名中加入置信度
                        if conf is not None:
                            new_filename = f"{file_stem}_{text}_conf{conf:.4f}.jpg"
                        else:
                            new_filename = f"{file_stem}_{text}.jpg"
                        cv2.imwrite(
                            str(curr_number_dir / new_filename), number_img)

                        # 打印时也显示置信度
                        if conf is not None:
                            print(
                                f"[OK] {file} -> Back: Saved, Number: {text} (conf: {conf:.4f})")
                        else:
                            print(
                                f"[OK] {file} -> Back: Saved, Number: {text}")
                    else:
                        print(
                            f"[Back Only] {file} -> Back: Saved, No Number Detected")
                else:
                    print(f"[Skip] {file} -> No Back Detected")

                count += 1
                if count % 100 == 0:
                    print(f"Processed {count} images...")

            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                traceback.print_exc()

    # Clean up temp file
    temp_ocr_path = number_output_path / "temp_ocr_process.jpg"
    if temp_ocr_path.exists():
        os.remove(temp_ocr_path)

    # Save skipped images log
    if skipped_images:
        # Save to the parent directory of number_output_path (likely 'output')
        skip_log_path = number_output_path.parent / "skipped_side_profile.txt"
        try:
            with open(skip_log_path, "w", encoding='utf-8') as f:
                f.write("Filename\tHip_Width\n")
                for line in skipped_images:
                    f.write(line + "\n")
            print(f"Skipped images log saved to {skip_log_path}")
        except Exception as e:
            print(f"Error saving skipped images log: {e}")
            
    print("Processing complete.")


if __name__ == "__main__":
    # Paths as configured on the server
    # INPUT_DIR = "/home/soft/Deep-EIoU-main/Deep-EIoU/output/04fea072"
    INPUT_DIR = "/home/soft/NAFNet/output"
    BACK_OUT_DIR = "/home/soft/Deep-EIoU-main/Deep-EIoU/output/back"
    NUMBER_OUT_DIR = "/home/soft/Deep-EIoU-main/Deep-EIoU/output/number"

    process_images(INPUT_DIR, BACK_OUT_DIR, NUMBER_OUT_DIR)
