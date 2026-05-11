from mmpose.apis import (inference_top_down_pose_model, init_pose_model,
                         vis_pose_result)
import os
import cv2
from ultralytics import YOLO
import uuid
import torch
from PIL import Image
import subprocess
import sys
import tempfile
import atexit

# 添加 NAFNet 路径
sys.path.append("/home/soft/NAFNet")

# 全局变量存储模型，避免重复加载
POSE_MODEL = None
NAFNET_MODEL = None
NUMBER_DETECTOR = None
PARSEQ_PROC = None
DEVICE = 'cuda:0'
# 临时定义的保存路径，防止报错
SAVE_DIR = "output/debug"
RESULTS = []

def _shutdown_parseq():
    global PARSEQ_PROC
    if PARSEQ_PROC is not None and PARSEQ_PROC.poll() is None:
        try:
            PARSEQ_PROC.stdin.write("EXIT\n")
            PARSEQ_PROC.stdin.flush()
            PARSEQ_PROC.wait(timeout=5)
        except Exception:
            PARSEQ_PROC.kill()
        PARSEQ_PROC = None

atexit.register(_shutdown_parseq)

def init_models():
    global POSE_MODEL, NUMBER_DETECTOR, NAFNET_MODEL, PARSEQ_PROC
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
    if NAFNET_MODEL is None:
        print("Loading NAFNet Deblur Model...")
        from basicsr.models import create_model
        from basicsr.utils.options import parse
        opt_path = "/home/soft/NAFNet/options/test/REDS/NAFNet-width64.yml"
        opt = parse(opt_path, is_train=False)
        opt["dist"] = False
        
        if "path" not in opt:
            opt["path"] = {}
        opt["path"]["pretrain_network_g"] = "/home/soft/NAFNet/experiments/pretrained_models/NAFNet-REDS-width64.pth"
        
        NAFNET_MODEL = create_model(opt)
    if PARSEQ_PROC is None or PARSEQ_PROC.poll() is not None:
        print("Starting PARSeq server...")
        _parseq_env = os.environ.copy()
        _parseq_env['PYTHONNOUSERSITE'] = '1'
        _parseq_env.pop('PYTHONPATH', None)
        PARSEQ_PROC = subprocess.Popen(
            [
                "/home/soft/miniconda3/envs/parseq/bin/python",
                "/home/soft/Deep-EIoU-main/Deep-EIoU/tracker/infer_server.py",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=_parseq_env,
        )
        ready_line = PARSEQ_PROC.stdout.readline().strip()
        if ready_line != "PARSEQ_READY":
            err = PARSEQ_PROC.stderr.read()
            raise RuntimeError("PARSeq server failed to start: {} {}".format(ready_line, err))
        print("PARSeq server ready.")

def deblur_image(img):
    """用 NAFNet 对图像去模糊 (in-process, 不走 subprocess)"""
    import numpy as np_lib
    from basicsr.utils import img2tensor as _img2tensor, tensor2img
    
    # BGR -> RGB -> float32 -> tensor
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np_lib.float32) / 255.0
    inp = _img2tensor(img_float, bgr2rgb=False, float32=True)
    
    NAFNET_MODEL.feed_data(data={"lq": inp.unsqueeze(dim=0)})
    if NAFNET_MODEL.opt["val"].get("grids", False):
        NAFNET_MODEL.grids()
    NAFNET_MODEL.test()
    if NAFNET_MODEL.opt["val"].get("grids", False):
        NAFNET_MODEL.grids_inverse()
    
    visuals = NAFNET_MODEL.get_current_visuals()
    sr_img = tensor2img([visuals["result"]])  # 返回 BGR numpy
    return sr_img


def check_readability(keypoints, bbox_width, bbox):
    import numpy as np

    valid_count = np.sum(keypoints[:, 2] > 0.3)
    if valid_count < 16:
        return False, 0.0, f"valid_kpts={valid_count}<16"   # ← 加原因

    L_HIP, R_HIP, L_ANKLE, R_ANKLE, R_WRIST = 11, 12, 15, 16, 10
    l_hip = keypoints[L_HIP]
    r_hip = keypoints[R_HIP]
    hip_width = np.sqrt((r_hip[0] - l_hip[0])**2 + (r_hip[1] - l_hip[1])**2)
    if hip_width < 6:
        return False, 0.0, f"hip_width={hip_width:.1f}<6"  # ← 加原因

    # l_ank_conf = keypoints[L_ANKLE, 2]
    # r_ank_conf = keypoints[R_ANKLE, 2]
    # R_wrist_conf = keypoints[R_WRIST, 2]
    # if l_ank_conf < 0.65 or r_ank_conf < 0.65 :
    #     return False, 0.0, f"ankle_conf=({l_ank_conf:.2f},{r_ank_conf:.2f})<0.65"  # ← 加原因
    # if R_wrist_conf < 0.75:
    #     return False, 0.0, f"wrist_conf={R_wrist_conf:.2f}<0.75"  # ← 加原因

    NOSE = 0
    nose = keypoints[NOSE]
    if nose[2] > 0.3:
        bbox_y, bbox_h = bbox[1], bbox[3]
        head_rel_y = (nose[1] - bbox_y) / bbox_h
        if 0.3 < head_rel_y < 0.7:
            return False, 0.0, f"nose_rel_y={head_rel_y:.2f} in (0.3,0.7)"  # ← 加原因

    return True, 1.0, "ok"


def recognize_number_v2(img, person_box, frame_id, save_root=None):
    """
    改进版号码识别流水线 + 保存中间结果
    
    Args:
        save_root: 保存根目录，例如 "vis_folder/timestamp"
                  如果为 None，则不保存中间结果
    
    Returns: (text, conf, intermediate_images) or None
        intermediate_images: {
            'readability_vis': 可读性分析可视化图片,
            'is_readable': bool,
            'back_img': 背部区域图片,
            'number_img': 号码区域图片
        }
    """
    init_models()
    x, y, w, h = person_box
    
    # 裁剪人物区域
    H_img, W_img = img.shape[:2]
    x1_p = max(0, int(x))
    y1_p = max(0, int(y))
    x2_p = min(W_img, int(x + w))
    y2_p = min(H_img, int(y + h))
    
    if x2_p <= x1_p or y2_p <= y1_p:
        return None
    
    person_crop = img[y1_p:y2_p, x1_p:x2_p]
    
    # === Step 1: NAFNet 去模糊 ===
    try:
        person_crop = deblur_image(person_crop)
    except Exception as e:
        print(f"[Deblur Warning] {e}, using original image")
    
    # === Step 2: 姿态估计 + 可读性判断 ===
    ph, pw = person_crop.shape[:2]
    person_results = [{'bbox': [0, 0, pw, ph]}]
    
    pose_results, _ = inference_top_down_pose_model(
        POSE_MODEL, person_crop, person_results, format='xyxy'
    )
    
    if not pose_results:
        return None
    
    keypoints = pose_results[0]['keypoints']
    is_readable, readability_score,reason = check_readability(keypoints, pw,person_box)
    
    # 可视化可读性分析结果
    readability_vis = visualize_readability_simple(
        person_crop, keypoints, is_readable, readability_score,reason
    )
    
    intermediate = {
        'readability_vis': readability_vis,
        'is_readable': is_readable,
        'readability_score': readability_score,
        'reason': reason,          # ← 新增这行
        'back_img': None,
        'number_img': None,
        'number_text': None,
        'number_conf': None,
    }
    
    # 保存可读性分析结果
    # if save_root is not None:
    #     readability_dir = os.path.join(save_root, "readability_analysis", str(track_id))
    #     os.makedirs(readability_dir, exist_ok=True)
    #     readable_suffix = "readable" if is_readable else "unreadable"
    #     readability_path = os.path.join(
    #         readability_dir, 
    #         f"{track_id}_frame_{frame_id}_{readable_suffix}.jpg"
    #     )
    #     cv2.imwrite(readability_path, readability_vis)
    
    if not is_readable:
        print(f"[Skip] frame {frame_id}: readability={readability_score:.3f}, not readable")
        return None, None, intermediate
    
    # === Step 3: 截背部 → 检测号码 → OCR ===
    back_bbox = get_back_bbox(pose_results[0], person_crop)
    if back_bbox is None:
        return None, None, intermediate
    
    bx1, by1, bx2, by2 = back_bbox
    back_img = person_crop[by1:by2, bx1:bx2]
    if back_img.size == 0:
        return None, None, intermediate
    
    intermediate['back_img'] = back_img.copy()
    
    
    number_bbox = yolo_number_detector(back_img)
    if number_bbox is None:
        return None, None, intermediate
    
    nx1, ny1, nx2, ny2 = number_bbox
    number_img = back_img[ny1:ny2, nx1:nx2]
    if number_img.size == 0:
        return None, None, intermediate
    
    intermediate['number_img'] = number_img.copy()
    
    number_res = call_parseq_persistent(number_img)
    
    text, conf = None, None
    if isinstance(number_res, tuple):
        text, conf = number_res
    
    if text:
        text = "".join([c for c in text if c.isdigit()])  # 只保留数字
    
    if not text:
        return None, None, intermediate
    
    intermediate['number_text'] = text
    intermediate['number_conf'] = conf
    
    # 保存号码区域（包含识别结果）
    # if save_root is not None:
    #     number_dir = os.path.join(save_root, "number_regions", str(track_id))
    #     os.makedirs(number_dir, exist_ok=True)
    #     number_path = os.path.join(
    #         number_dir, 
    #         f"{track_id}_frame_{frame_id}_num_{text}_conf_{conf:.4f}.jpg"
    #     )
    #     cv2.imwrite(number_path, number_img)
    
    # print(f"[OCR] track {track_id} frame {frame_id}: number={text}, conf={conf:.4f}, readability={readability_score:.3f}")
    return text, conf, intermediate

## 保存号码识别过程图片
def save_intermediate(intermediate, track_id, frame_id, save_root, det_idx=None):
    if intermediate is None:
        return
    os.makedirs(save_root, exist_ok=True)
    id_str = f"{track_id}_{det_idx}" if det_idx is not None else str(track_id)

    if intermediate.get('readability_vis') is not None:
        d = os.path.join(save_root, "readability", str(track_id))
        os.makedirs(d, exist_ok=True)
        reason_str = intermediate.get('reason', '')
        # 文件名不能含特殊字符，替换掉 < > = 空格
        safe_reason = reason_str.replace('<', 'lt').replace('>', 'gt').replace('=', '_').replace(' ', '_')

        if intermediate['is_readable']:
            suffix = "readable"
        else:
            suffix = f"unreadable_{safe_reason}"
        cv2.imwrite(os.path.join(d, f"frame{frame_id}_{id_str}_{suffix}.jpg"), intermediate['readability_vis'])
        
    if intermediate.get('back_img') is not None:
        d = os.path.join(save_root, "back", str(track_id))
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"frame{frame_id}_{id_str}_back.jpg"), intermediate['back_img'])

    if intermediate.get('number_img') is not None and intermediate.get('number_text') is not None:
        d = os.path.join(save_root, "number", str(track_id))
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"frame{frame_id}_{id_str}_number_{intermediate['number_text']}_{intermediate['number_conf']:.4f}.jpg"), intermediate['number_img'])

def visualize_readability_simple(img, keypoints, is_readable, readability_score,reason=""):
    """
    简单可视化可读性分析结果（红色/绿色边框）
    """
    import numpy as np
    
    vis_img = img.copy()
    h, w = vis_img.shape[:2]
    
    L_SH, R_SH = 5, 6
    L_HIP, R_HIP = 11, 12
    
    l_sh, r_sh = keypoints[L_SH], keypoints[R_SH]
    l_hip, r_hip = keypoints[L_HIP], keypoints[R_HIP]
    
    # 绘制肩膀连线（黄色）
    if l_sh[2] > 0.3 and r_sh[2] > 0.3:
        cv2.line(vis_img,
                 (int(l_sh[0]), int(l_sh[1])),
                 (int(r_sh[0]), int(r_sh[1])),
                 (0, 255, 255), 2)
    
    # 绘制髋部连线（白色）
    if l_hip[2] > 0.3 and r_hip[2] > 0.3:
        cv2.line(vis_img,
                 (int(l_hip[0]), int(l_hip[1])),
                 (int(r_hip[0]), int(r_hip[1])),
                 (255, 255, 255), 2)
    
    # 绘制边框：绿色=可读，红色=不可读
    if is_readable:
        color = (0, 255, 0)
        line1 = "Readable"
        line2 = f"score: {readability_score:.3f}"
    else:
        color = (0, 0, 255)
        line1 = "Unreadable"
        line2 = reason

    cv2.rectangle(vis_img, (5, 5), (w-5, h-5), color, 5)
    cv2.putText(vis_img, line1, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(vis_img, line2, (10, 58),   # y 偏移约 28px（字号0.6对应行高）
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    
    return vis_img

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
            number_img = back_img[y1:y2, x1:x2]
            cv2.imwrite(f"{debug_dir}/number_box_{unique_id}.jpg", number_img)
            number_res = call_parseq_persistent(number_img)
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

    # Expand boundaries by 20% of shoulder width
    w_box = x2 - x1
    if w_box > 0:
        margin = w_box * 0.25
        x1 -= margin
        x2 += margin
        y1 -= margin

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

def call_parseq_persistent(number_img_bgr):
    """通过常驻 PARSeq 子进程推理，经 stdin/stdout 管道通信，模型只加载一次"""
    global PARSEQ_PROC
    fd, tmp_path = tempfile.mkstemp(suffix=".jpg", prefix="parseq_")
    os.close(fd)
    try:
        cv2.imwrite(tmp_path, number_img_bgr)

        if PARSEQ_PROC is None or PARSEQ_PROC.poll() is not None:
            init_models()

        PARSEQ_PROC.stdin.write(tmp_path + "\n")
        PARSEQ_PROC.stdin.flush()
        result = PARSEQ_PROC.stdout.readline().strip()

        if result.startswith("OK "):
            parts = result[3:].rsplit(" ", 1)
            text = parts[0]
            conf = float(parts[1])
            return text, conf
        else:
            print("[PARSeq] {}".format(result))
            return None, None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# def ocr_number_recognizer(img,img_name):
#     # 预处理 + batch 维度
#     img_tensor = PARSEQ_IMG_TRANSFORM(img).unsqueeze(0).to(DEVICE)

#     # 推理
#     logits = PARSEQ(img_tensor)
#     pred = logits.softmax(-1)

#     # 解码
#     label, confidence = PARSEQ.tokenizer.decode(pred)

#     text = label[0]
#     conf = confidence[0].mean().item()

#     print(f"{img_name:30s} -> {text}  (conf={conf:.3f})")

#     RESULTS.append(f"{img_name}\t{text}\t{conf:.4f}")

def print_final_results():
    print("\n=== 最终识别结果 ===")
    for res in RESULTS:
        print(res)