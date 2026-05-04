from mmpose.apis import (inference_top_down_pose_model, init_pose_model,
                         vis_pose_result)
import os
import cv2
from ultralytics import YOLO
import uuid
import torch
from PIL import Image
import subprocess


# 全局变量存储模型，避免重复加载
POSE_MODEL = None
NUMBER_DETECTOR = None
DEVICE = 'cuda:0'
# 临时定义的保存路径，防止报错
SAVE_DIR = "output/debug"
RESULTS = []

def init_models():
    global POSE_MODEL, NUMBER_DETECTOR
    if POSE_MODEL is None:
        print("Loading Pose Model...")
        POSE_MODEL = init_pose_model(
            "/home/soft/Deep-EIoU-main/Deep-EIoU/checkpoints/ViTPose_huge_coco_256x192.py", 
            "/home/soft/Deep-EIoU-main/Deep-EIoU/checkpoints/vitpose-h.pth", 
            device=DEVICE
        )
    if NUMBER_DETECTOR is None:
        print("Loading Number Detector...")
        NUMBER_DETECTOR = YOLO("/home/soft/xcm/runs/detect/train10/weights/best.pt")




def recognize_number(img,person_box,track_id):
    # 确保模型已加载
    init_models()
    x, y, w, h = person_box
    
    # --- DEBUG: 保存接收到的图片 ---
    debug_dir = "debug_images"
    os.makedirs(debug_dir, exist_ok=True)
    unique_id = str(uuid.uuid4())[:8]
    
    # 1. 保存原始整图 (如果太大可以注释掉)
    # cv2.imwrite(f"{debug_dir}/full_{unique_id}.jpg", img)
    
    # 2. 保存裁剪出的人物图 (用于确认 person_box 是否正确)
    x_int, y_int, w_int, h_int = int(x), int(y), int(w), int(h)
    # 简单的边界检查
    H_img, W_img = img.shape[:2]
    x_int = max(0, x_int)
    y_int = max(0, y_int)
    x2_int = min(W_img, x_int + w_int)
    y2_int = min(H_img, y_int + h_int)
    
    if x2_int > x_int and y2_int > y_int:
        person_crop = img[y_int:y2_int, x_int:x2_int]
        cv2.imwrite(f"{debug_dir}/person_{unique_id}.jpg", person_crop)
    # -----------------------------

    person_results = [{
        'bbox': [x, y, x + w, y + h]
    }]
    pose_results,returned_outputs = inference_top_down_pose_model(
        POSE_MODEL,
        img,
        person_results,
        format ='xyxy'
    )
    back_bbox = get_back_bbox(pose_results[0], img)

    if back_bbox is not None:
        x1, y1, x2, y2 = back_bbox
        print(f"back_box{x1,y1,x2,y2}")
        back_img = img[y1:y2, x1:x2]
        
        cv2.imwrite(f"{debug_dir}/back_box_{unique_id}.jpg", back_img)

        # yolo背号识别出数字区域
        number_bbox = yolo_number_detector(back_img)
        
        if number_bbox is not None:
            x1,y1,x2,y2=number_bbox
            print(f"numberboxs:{x1,y1,x2,y2}")
            cv2.imwrite(f"{debug_dir}/number_box_{unique_id}.jpg", back_img[y1:y2, x1:x2])
            number_img = back_img[y1:y2, x1:x2]
            # 对数字区域进行ocr识别
            number_res = call_parseq_sync(f"{debug_dir}/number_box_{unique_id}.jpg")
            print(f"number_res{number_res}")
            
            text = number_res
            conf = None
            if isinstance(number_res, tuple):
                text, conf = number_res
            
            RESULTS.append(f"number_box_{unique_id}.jpg\t{text}\t{conf}")
            return text, conf
            # ocr_number_recognizer(number_img,f"back_box_{unique_id}_{track_id}")
        else:
            # 未检测到数字
            return None


def get_back_bbox(pose_results, img):
    """
    pose_results: 单个人的 mmpose 结果
    return: [x1, y1, x2, y2] or None
    """

    keypoints = pose_results['keypoints']  # (17, 3)

    # COCO index
    L_SH, R_SH = 5, 6
    L_HIP, R_HIP = 11, 12

    # 置信度过滤
    for idx in [L_SH, R_SH, L_HIP, R_HIP]:
        if keypoints[idx][2] < 0.3:
            return None

    l_sh, r_sh = keypoints[L_SH][:2], keypoints[R_SH][:2]
    l_hip, r_hip = keypoints[L_HIP][:2], keypoints[R_HIP][:2]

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


def yolo_number_detector(img):
    # =========================
    # 配置区
    # =========================
    # MODEL_PATH 已经移到 init_models
    
    IMG_SIZE = 416
    CONF_THRES = 0.25
    DEVICE = 0

    # =========================
    # 初始化
    # =========================
    os.makedirs(SAVE_DIR, exist_ok=True)
    # model = YOLO(MODEL_PATH) # 使用全局 NUMBER_DETECTOR


    h, w, _ = img.shape

    results = NUMBER_DETECTOR(
        img,
        imgsz=IMG_SIZE,
        conf=CONF_THRES,
        device=DEVICE
    )[0]


    for i, box in enumerate(results.boxes):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        det_conf = box.conf.item()

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        # area = (x2 - x1) * (y2 - y1)
        # aspect = (y2 - y1) / (x2 - x1 + 1e-6)

        # if area < 1500:
        #     continue
        # if aspect < 1.2:
        #     continue

        return [x1,y1,x2,y2]

def call_parseq_sync(img_path):
    cmd = [
        "/home/soft/miniconda3/envs/PARSeq/bin/python",
        "/home/soft/Deep-EIoU-main/Deep-EIoU/tracker/infer.py",
        img_path
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    output = result.stdout.strip()
    
    # 尝试解析 "text conf" 格式
    parts = output.split()
    print(f"parts{parts}")
    if len(parts) >= 2:
        try:
            # 假设最后一部分是置信度
            conf = float(parts[-1])
            text = " ".join(parts[:-1])
            return text, conf
        except ValueError:
            pass
            
    return output, None


def process_folder(root_dir):
    init_models()
    
    for subdir, dirs, files in os.walk(root_dir):
        for file in files:
            if file.startswith("person") and file.lower().endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(subdir, file)
                print(f"Processing: {img_path}")
                
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"Failed to read image: {img_path}")
                        continue
                    
                    # Assume the whole image is the person box for this task
                    h, w = img.shape[:2]
                    person_box = [0, 0, w, h]
                    track_id = "batch" # Placeholder ID
                    
                    # Reuse the recognition logic, but modified to save in place
                    # Instead of calling recognize_number directly which is tailored for tracking loop,
                    # we'll extract the core logic here to save files in the specific subdir.
                    
                    # 1. Pose estimation to get back
                    person_results = [{'bbox': person_box}]
                    pose_results, _ = inference_top_down_pose_model(
                        POSE_MODEL, img, person_results, format='xyxy'
                    )
                    back_bbox = get_back_bbox(pose_results[0], img)
                    
                    if back_bbox is not None:
                        x1, y1, x2, y2 = back_bbox
                        back_img = img[y1:y2, x1:x2]
                        
                        # Save back image
                        back_filename = os.path.splitext(file)[0] + "_back.jpg"
                        back_save_path = os.path.join(subdir, back_filename)
                        cv2.imwrite(back_save_path, back_img)
                        print(f"Saved back image: {back_save_path}")
                        
                        # 2. YOLO number detection
                        number_bbox = yolo_number_detector(back_img)
                        
                        if number_bbox is not None:
                            nx1, ny1, nx2, ny2 = number_bbox
                            number_img = back_img[ny1:ny2, nx1:nx2]
                            
                            # Save temp number image for recognition
                            temp_num_path = os.path.join(subdir, "temp_number.jpg")
                            cv2.imwrite(temp_num_path, number_img)
                            
                            # 3. Recognition
                            res = call_parseq_sync(temp_num_path)
                            
                            # Clean up temp file
                            if os.path.exists(temp_num_path):
                                os.remove(temp_num_path)
                                
                            text = None
                            conf = None
                            if isinstance(res, tuple):
                                text, conf = res
                            else:
                                text = str(res) if res else None
                            
                            # 检查 text 是否有效
                            if not text or text == "":
                                text = "unknown"
                                
                            # Save number image with result
                            # Clean text to be filename safe
                            safe_text = "".join([c for c in text if c.isalnum()])
                            if not safe_text:
                                safe_text = "unknown"
                                
                            # 在文件名中加入置信度
                            if conf is not None:
                                num_filename = os.path.splitext(file)[0] + f"_number_{safe_text}_conf{conf:.4f}.jpg"
                            else:
                                num_filename = os.path.splitext(file)[0] + f"_number_{safe_text}.jpg"
                            num_save_path = os.path.join(subdir, num_filename)
                            cv2.imwrite(num_save_path, number_img)
                            print(f"Saved number image: {num_save_path}")
                        else:
                            print(f"No number detected in: {back_save_path}")
                    else:
                        print(f"No back detected in: {img_path}")
                        
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")

if __name__ == "__main__":
    # Example usage:
    process_folder("/home/soft/NAFNet/deblur-output-person")
