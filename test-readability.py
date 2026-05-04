#!/usr/bin/env python3
"""
测试号码可读性分析脚本
分析单张图片的号码可读性
"""
import os
import sys
import cv2
import numpy as np
import math

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tracker.number_pipeline as np_module
from tracker.number_pipeline import init_models, inference_top_down_pose_model, vis_pose_result


def calculate_number_readability(keypoints, bbox_width, ocr_confidence=None, ocr_text=None):
    """
    评估号码的可读性程度
    
    Args:
        keypoints: (17, 3), COCO关键点
        bbox_width: 人物框宽度
        ocr_confidence: OCR识别置信度（可选）
        ocr_text: OCR识别结果（可选）
    
    Returns:
        readability: float (0-1), 号码可读性得分
        analysis: dict, 详细分析结果
    """
    L_SH, R_SH = 5, 6
    L_HIP, R_HIP = 11, 12
    
    l_sh, r_sh = keypoints[L_SH], keypoints[R_SH]
    l_hip, r_hip = keypoints[L_HIP], keypoints[R_HIP]
    
    # 检查关键点置信度
    min_conf = min(l_sh[2], r_sh[2], l_hip[2], r_hip[2])
    if min_conf < 0.3:
        return None, {'reason': '关键点置信度过低', 'keypoint_conf': min_conf}
    
    # === 指标1: 肩宽比例 ===
    shoulder_width = np.sqrt((r_sh[0] - l_sh[0])**2 + (r_sh[1] - l_sh[1])**2)
    shoulder_ratio = shoulder_width / (bbox_width + 1e-6)
    
    # === 指标2: 髋宽比例 ===
    hip_width = np.sqrt((r_hip[0] - l_hip[0])**2 + (r_hip[1] - l_hip[1])**2)
    hip_ratio = hip_width / (bbox_width + 1e-6)
    
    # === 指标3: 躯干对称性 ===
    left_torso = np.sqrt((l_sh[0] - l_hip[0])**2 + (l_sh[1] - l_hip[1])**2)
    right_torso = np.sqrt((r_sh[0] - r_hip[0])**2 + (r_sh[1] - r_hip[1])**2)
    torso_symmetry = min(left_torso, right_torso) / (max(left_torso, right_torso) + 1e-6)
    
    # === 指标4: 肩髋比例 ===
    shoulder_hip_ratio = shoulder_width / (hip_width + 1e-6)
    
    # === 综合评分 ===
    # 肩宽比例得分 (最重要的指标)
    if shoulder_ratio > 0.45:
        shoulder_score = 1.0  # 正对摄像机
    elif shoulder_ratio > 0.35:
        shoulder_score = 0.9  # 轻微偏转
    elif shoulder_ratio > 0.25:
        shoulder_score = 0.7  # 中等偏转，号码可能部分可见
    elif shoulder_ratio > 0.15:
        shoulder_score = 0.4  # 较大偏转，号码可能不完整
    else:
        shoulder_score = 0.1  # 严重侧身，号码基本不可见
    
    # 对称性得分
    symmetry_score = torso_symmetry  # 0-1
    
    # 综合可读性得分 (加权平均)
    readability = 0.7 * shoulder_score + 0.3 * symmetry_score
    
    # === OCR结果融合 ===
    ocr_warning = None
    if ocr_confidence is not None and ocr_text is not None:
        # 如果OCR置信度低但姿态看起来正面，可能是模糊/遮挡
        if ocr_confidence < 0.5 and readability > 0.7:
            ocr_warning = "姿态正常但OCR置信度低，可能号码模糊或被遮挡"
        # 如果OCR识别结果只有1位但预期应该是2位
        if len(str(ocr_text)) == 1 and readability < 0.6:
            ocr_warning = "可能因侧身导致号码不完整"
    
    analysis = {
        'shoulder_width': shoulder_width,
        'hip_width': hip_width,
        'shoulder_ratio': shoulder_ratio,
        'hip_ratio': hip_ratio,
        'shoulder_hip_ratio': shoulder_hip_ratio,
        'left_torso': left_torso,
        'right_torso': right_torso,
        'torso_symmetry': torso_symmetry,
        'shoulder_score': shoulder_score,
        'symmetry_score': symmetry_score,
        'readability': readability,
        'keypoint_conf': min_conf,
        'ocr_warning': ocr_warning,
    }
    
    return readability, analysis


def get_readability_level(readability):
    """
    将可读性得分转换为等级
    """
    if readability is None:
        return "UNKNOWN", "无法判断"
    elif readability >= 0.8:
        return "HIGH", "号码清晰可读"
    elif readability >= 0.6:
        return "MEDIUM", "号码可能可读"
    elif readability >= 0.4:
        return "LOW", "号码可能不完整"
    else:
        return "VERY_LOW", "号码可能不可见"


def visualize_readability(img, keypoints, readability, analysis):
    """
    在图像上可视化可读性分析结果
    """
    vis_img = img.copy()
    
    L_SH, R_SH = 5, 6
    L_HIP, R_HIP = 11, 12
    
    l_sh, r_sh = keypoints[L_SH], keypoints[R_SH]
    l_hip, r_hip = keypoints[L_HIP], keypoints[R_HIP]
    
    # 绘制关键点连线
    # 肩膀连线（黄色）
    if l_sh[2] > 0.3 and r_sh[2] > 0.3:
        cv2.line(vis_img,
                 (int(l_sh[0]), int(l_sh[1])),
                 (int(r_sh[0]), int(r_sh[1])),
                 (0, 255, 255), 3)
    
    # 髋部连线（白色）
    if l_hip[2] > 0.3 and r_hip[2] > 0.3:
        cv2.line(vis_img,
                 (int(l_hip[0]), int(l_hip[1])),
                 (int(r_hip[0]), int(r_hip[1])),
                 (255, 255, 255), 3)
    
    # 左躯干（蓝色）
    if l_sh[2] > 0.3 and l_hip[2] > 0.3:
        cv2.line(vis_img,
                 (int(l_sh[0]), int(l_sh[1])),
                 (int(l_hip[0]), int(l_hip[1])),
                 (255, 0, 0), 2)
    
    # 右躯干（红色）
    if r_sh[2] > 0.3 and r_hip[2] > 0.3:
        cv2.line(vis_img,
                 (int(r_sh[0]), int(r_sh[1])),
                 (int(r_hip[0]), int(r_hip[1])),
                 (0, 0, 255), 2)
    
    # 绘制颜色编码边框
    if readability is None:
        color = (128, 128, 128)  # 灰色 - 未知
    elif readability >= 0.8:
        color = (0, 255, 0)      # 绿色 - 高可读性
    elif readability >= 0.6:
        color = (0, 255, 255)    # 黄色 - 中等可读性
    elif readability >= 0.4:
        color = (0, 165, 255)    # 橙色 - 低可读性
    else:
        color = (0, 0, 255)      # 红色 - 很低可读性
    
    h, w = vis_img.shape[:2]
    cv2.rectangle(vis_img, (5, 5), (w-5, h-5), color, 5)
    
    # 添加文字标注
    level, desc = get_readability_level(readability)
    y_offset = 30
    
    if readability is not None:
        cv2.putText(vis_img, f"{readability:.3f} ({level})", 
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        y_offset += 35
        
        # cv2.putText(vis_img, f"Shoulder Ratio: {analysis['shoulder_ratio']:.3f}", 
        #             (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # y_offset += 30
        
        # cv2.putText(vis_img, f"Torso Symmetry: {analysis['torso_symmetry']:.3f}", 
        #             (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # y_offset += 30
        
        # cv2.putText(vis_img, f"S/H Ratio: {analysis['shoulder_hip_ratio']:.3f}", 
        #             (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # y_offset += 30
        
        # cv2.putText(vis_img, desc, 
        #             (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(vis_img, "Cannot analyze", 
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    return vis_img


def analyze_image(img_path, save_path=None):
    """
    分析单张图片的号码可读性
    """
    print(f"分析图片: {img_path}")
    
    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误: 无法读取图片 {img_path}")
        return None
    
    h, w = img.shape[:2]
    print(f"图片尺寸: {w}x{h}")
    
    # 初始化姿态估计模型
    print("初始化姿态估计模型...")
    init_models()
    pose_model = np_module.POSE_MODEL
    
    # 假设整个图片是一个人
    person_results = [{'bbox': [0, 0, w, h]}]
    
    # 姿态估计
    print("执行姿态估计...")
    pose_results, _ = inference_top_down_pose_model(
        pose_model,
        img,
        person_results,
        bbox_thr=None,
        format='xyxy'
    )
    
    if not pose_results:
        print("错误: 未检测到姿态")
        return None
    
    # 获取关键点
    keypoints = pose_results[0]['keypoints']
    print(f"检测到 {len(keypoints)} 个关键点")
    
    # 计算可读性
    print("\n计算号码可读性...")
    readability, analysis = calculate_number_readability(keypoints, w)
    
    # 打印详细分析结果
    print("\n" + "="*60)
    print("号码可读性分析结果")
    print("="*60)
    
    if readability is not None:
        level, desc = get_readability_level(readability)
        
        print(f"\n【总体评估】")
        print(f"  可读性得分: {readability:.3f}")
        print(f"  可读性等级: {level}")
        print(f"  评估结论: {desc}")
        
        print(f"\n【详细指标】")
        print(f"  肩宽: {analysis['shoulder_width']:.1f} px")
        print(f"  髋宽: {analysis['hip_width']:.1f} px")
        print(f"  肩宽比例 (肩宽/图宽): {analysis['shoulder_ratio']:.3f}")
        print(f"  髋宽比例 (髋宽/图宽): {analysis['hip_ratio']:.3f}")
        print(f"  肩髋比例 (肩宽/髋宽): {analysis['shoulder_hip_ratio']:.3f}")
        print(f"  左躯干长度: {analysis['left_torso']:.1f} px")
        print(f"  右躯干长度: {analysis['right_torso']:.1f} px")
        print(f"  躯干对称性: {analysis['torso_symmetry']:.3f}")
        
        print(f"\n【评分细节】")
        print(f"  肩宽得分 (权重70%): {analysis['shoulder_score']:.3f}")
        print(f"  对称性得分 (权重30%): {analysis['symmetry_score']:.3f}")
        print(f"  关键点置信度: {analysis['keypoint_conf']:.3f}")
        
        print(f"\n【判断依据】")
        if analysis['shoulder_ratio'] > 0.45:
            print(f"  ✓ 肩宽比例 > 0.45: 正对摄像机")
        elif analysis['shoulder_ratio'] > 0.35:
            print(f"  ✓ 肩宽比例 > 0.35: 轻微偏转")
        elif analysis['shoulder_ratio'] > 0.25:
            print(f"  ⚠ 肩宽比例 > 0.25: 中等偏转，号码可能部分可见")
        elif analysis['shoulder_ratio'] > 0.15:
            print(f"  ⚠ 肩宽比例 > 0.15: 较大偏转，号码可能不完整")
        else:
            print(f"  ✗ 肩宽比例 < 0.15: 严重侧身，号码基本不可见")
        
        if analysis['torso_symmetry'] > 0.8:
            print(f"  ✓ 躯干对称性 > 0.8: 身体基本对称")
        elif analysis['torso_symmetry'] > 0.6:
            print(f"  ⚠ 躯干对称性 > 0.6: 身体略有偏转")
        else:
            print(f"  ✗ 躯干对称性 < 0.6: 身体明显偏转")
    else:
        print(f"\n无法分析: {analysis.get('reason', '未知原因')}")
    
    print("="*60 + "\n")
    
    # 可视化
    print("生成可视化结果...")
    vis_img = vis_pose_result(
        pose_model,
        img,
        pose_results,
        dataset='TopDownCocoDataset',
        kpt_score_thr=0.3,
        radius=4,
        thickness=2,
        show=False
    )
    
    vis_img = visualize_readability(vis_img, keypoints, readability, analysis)
    
    # 保存结果
    if save_path is None:
        save_path = img_path.replace('.jpg', '_readability.jpg')
    
    cv2.imwrite(save_path, vis_img)
    print(f"可视化结果已保存到: {save_path}")
    
    return readability, analysis


def main():
    # 测试图片路径
    img_path = "/home/soft/NAFNet/output/1/1_3.jpg"
    save_path = "/home/soft/Deep-EIoU-main/output/readability_analysis.jpg"
    
    analyze_image(img_path, save_path)


if __name__ == "__main__":
    main()