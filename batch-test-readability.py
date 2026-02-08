#!/usr/bin/env python3
"""
批量号码可读性分析脚本
分析指定文件夹中所有图片的号码可读性
保持原有文件夹结构输出结果，每个子文件夹生成一个分析报告
"""
import os
import sys
import cv2
import numpy as np
import math
from pathlib import Path
from tqdm import tqdm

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
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y_offset += 30
        
        # cv2.putText(vis_img, f"S_ratio: {analysis['shoulder_ratio']:.3f}", 
        #             (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        # y_offset += 25
        
        # cv2.putText(vis_img, f"Symmetry: {analysis['torso_symmetry']:.3f}", 
        #             (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    else:
        cv2.putText(vis_img, "Cannot analyze", 
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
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
    pose_results, _ = inference_top_down_pose_model(
        pose_model,
        img,
        person_results,
        bbox_thr=None,
        format='xyxy'
    )
    
    result = {
        'image_path': img_path,
        'is_readable': None,
        'readability': None,
        'level': None,
        'description': None,
        'shoulder_ratio': None,
        'torso_symmetry': None,
        'analysis': None
    }
    
    if pose_results:
        keypoints = pose_results[0]['keypoints']
        readability, analysis = calculate_number_readability(keypoints, w)
        
        if readability is not None:
            level, desc = get_readability_level(readability)
            result['is_readable'] = readability >= 0.4
            result['readability'] = readability
            result['level'] = level
            result['description'] = desc
            result['shoulder_ratio'] = analysis['shoulder_ratio']
            result['torso_symmetry'] = analysis['torso_symmetry']
            result['analysis'] = analysis
            
            # 可视化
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
    
    # 按子文件夹组织图片
    subfolders = {}
    for subfolder in sorted(input_root.iterdir()):
        if subfolder.is_dir():
            img_files = list(subfolder.glob('*.jpg')) + list(subfolder.glob('*.png'))
            if img_files:
                subfolders[subfolder.name] = sorted(img_files)
    
    print(f"找到 {len(subfolders)} 个子文件夹")
    
    # 处理每个子文件夹
    for folder_name, img_files in subfolders.items():
        print(f"\n处理文件夹: {folder_name} ({len(img_files)} 张图片)")
        
        # 创建输出文件夹
        output_folder = output_root / folder_name
        output_folder.mkdir(parents=True, exist_ok=True)
        
        # 处理该文件夹中的所有图片
        results = []
        for img_path in tqdm(img_files, desc=f"  {folder_name}"):
            # 构建输出路径
            save_path = output_folder / img_path.name
            
            # 处理图片
            result = process_single_image(str(img_path), str(save_path), pose_model)
            if result:
                results.append(result)
        
        # 生成该文件夹的分析报告
        report_path = output_folder / f"{folder_name}_readability_report.txt"
        generate_report(results, report_path, folder_name)
        print(f"  报告已保存: {report_path}")
    
    # 生成总体统计报告
    generate_summary(input_root, output_root, subfolders)
    print(f"\n所有处理完成！结果保存在: {output_root}")


def generate_report(results, report_path, folder_name):
    """
    生成单个文件夹的分析报告
    """
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"号码可读性分析报告 - 文件夹: {folder_name}\n")
        f.write("="*80 + "\n\n")
        
        # 统计信息
        total = len(results)
        readable_count = sum(1 for r in results if r['is_readable'] is True)
        unreadable_count = sum(1 for r in results if r['is_readable'] is False)
        unknown_count = sum(1 for r in results if r['is_readable'] is None)
        
        # 按等级统计
        high_count = sum(1 for r in results if r['level'] == 'HIGH')
        medium_count = sum(1 for r in results if r['level'] == 'MEDIUM')
        low_count = sum(1 for r in results if r['level'] == 'LOW')
        very_low_count = sum(1 for r in results if r['level'] == 'VERY_LOW')
        
        f.write(f"总图片数: {total}\n\n")
        
        f.write("【可读性统计】\n")
        f.write(f"  可读 (得分≥0.4): {readable_count} ({readable_count/total*100:.1f}%)\n")
        f.write(f"  不可读 (得分<0.4): {unreadable_count} ({unreadable_count/total*100:.1f}%)\n")
        f.write(f"  无法判断: {unknown_count} ({unknown_count/total*100:.1f}%)\n\n")
        
        f.write("【等级分布】\n")
        f.write(f"  HIGH (≥0.8): {high_count} ({high_count/total*100:.1f}%)\n")
        f.write(f"  MEDIUM (0.6-0.8): {medium_count} ({medium_count/total*100:.1f}%)\n")
        f.write(f"  LOW (0.4-0.6): {low_count} ({low_count/total*100:.1f}%)\n")
        f.write(f"  VERY_LOW (<0.4): {very_low_count} ({very_low_count/total*100:.1f}%)\n\n")
        
        # 平均指标
        valid_results = [r for r in results if r['readability'] is not None]
        if valid_results:
            avg_readability = sum(r['readability'] for r in valid_results) / len(valid_results)
            avg_shoulder = sum(r['shoulder_ratio'] for r in valid_results) / len(valid_results)
            avg_symmetry = sum(r['torso_symmetry'] for r in valid_results) / len(valid_results)
            
            f.write("【平均指标】\n")
            f.write(f"  平均可读性: {avg_readability:.3f}\n")
            f.write(f"  平均肩宽比例: {avg_shoulder:.3f}\n")
            f.write(f"  平均躯干对称性: {avg_symmetry:.3f}\n\n")
        
        f.write("="*80 + "\n\n")
        f.write("【详细结果】\n\n")
        
        # 详细结果
        for r in results:
            img_name = Path(r['image_path']).name
            f.write(f"图片: {img_name}\n")
            
            if r['readability'] is not None:
                f.write(f"  可读性得分: {r['readability']:.3f}\n")
                f.write(f"  等级: {r['level']} - {r['description']}\n")
                f.write(f"  肩宽比例: {r['shoulder_ratio']:.3f}\n")
                f.write(f"  躯干对称性: {r['torso_symmetry']:.3f}\n")
                
                analysis = r['analysis']
                f.write(f"  肩宽: {analysis['shoulder_width']:.1f}px\n")
                f.write(f"  髋宽: {analysis['hip_width']:.1f}px\n")
                f.write(f"  肩髋比例: {analysis['shoulder_hip_ratio']:.3f}\n")
                f.write(f"  关键点置信度: {analysis['keypoint_conf']:.3f}\n")
            else:
                f.write(f"  无法分析（关键点置信度过低）\n")
            
            f.write("\n")


def generate_summary(input_root, output_root, subfolders):
    """
    生成总体统计报告
    """
    summary_path = output_root / "readability_summary.txt"
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("号码可读性分析 - 总体统计报告\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"输入目录: {input_root}\n")
        f.write(f"输出目录: {output_root}\n")
        f.write(f"子文件夹数量: {len(subfolders)}\n\n")
        
        f.write("="*80 + "\n\n")
        f.write("【各文件夹统计】\n\n")
        
        total_images = 0
        total_readable = 0
        total_unreadable = 0
        
        for folder_name in sorted(subfolders.keys()):
            report_path = output_root / folder_name / f"{folder_name}_readability_report.txt"
            
            if report_path.exists():
                # 简单统计（从报告文件中提取）
                img_count = len(subfolders[folder_name])
                total_images += img_count
                
                f.write(f"文件夹 {folder_name}:\n")
                f.write(f"  图片数量: {img_count}\n")
                f.write(f"  详细报告: {report_path.name}\n\n")
        
        f.write("="*80 + "\n")
        f.write(f"\n总图片数: {total_images}\n")
        f.write(f"\n处理完成时间: {Path(summary_path).stat().st_mtime}\n")
    
    print(f"\n总体统计报告已保存: {summary_path}")


def main():
    input_root = "/home/soft/NAFNet/output"
    output_root = "/home/soft/Deep-EIoU-main/Deep-EIoU/output"
    
    print(f"输入目录: {input_root}")
    print(f"输出目录: {output_root}")
    print()
    
    batch_process(input_root, output_root)


if __name__ == "__main__":
    main()