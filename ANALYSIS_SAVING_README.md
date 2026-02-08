# 号码识别流程分析保存功能说明

## 概述

此次修改为号码识别流程添加了完整的中间结果保存功能，方便调试和分析。所有分析结果会按照 tracklet ID 分类保存。

## 文件夹结构

```
vis_folder/
  └── 2026_02_06_12_30_45/  (timestamp)
      ├── tracklets/  (原有的tracklet原图)
      │   ├── 1/
      │   │   ├── 1_0.jpg
      │   │   ├── 1_20.jpg
      │   │   └── ...
      │   └── 2/
      │       └── ...
      │
      ├── readability_analysis/  (新增：可读性分析结果)
      │   ├── 1/  (track_id)
      │   │   ├── 1_frame_20_readable.jpg    (绿色边框 = 可读)
      │   │   ├── 1_frame_40_unreadable.jpg  (红色边框 = 不可读)
      │   │   └── ...
      │   └── 2/
      │       └── ...
      │
      ├── back_regions/  (新增：背部区域截图)
      │   ├── 1/
      │   │   ├── 1_frame_20_back.jpg
      │   │   ├── 1_frame_60_back.jpg
      │   │   └── ...
      │   └── 2/
      │       └── ...
      │
      └── number_regions/  (新增：号码区域 + 识别结果)
          ├── 1/
          │   ├── 1_frame_20_num_18_conf_0.9876.jpg
          │   ├── 1_frame_60_num_18_conf_0.9912.jpg
          │   └── ...
          └── 2/
              └── ...
```

## 文件命名规则

### 1. 可读性分析结果 (readability_analysis/)
- 格式: `{track_id}_frame_{frame_id}_{readable|unreadable}.jpg`
- 示例: `1_frame_20_readable.jpg`
- 说明:
  - **绿色边框**: 表示可读 (readability >= 0.6)
  - **红色边框**: 表示不可读
  - 图片上会显示肩膀和髋部连线，便于分析

### 2. 背部区域 (back_regions/)
- 格式: `{track_id}_frame_{frame_id}_back.jpg`
- 示例: `1_frame_20_back.jpg`
- 说明: 仅当可读性判断为"可读"时才会保存背部区域

### 3. 号码区域 (number_regions/)
- 格式: `{track_id}_frame_{frame_id}_num_{number}_conf_{confidence}.jpg`
- 示例: `1_frame_20_num_18_conf_0.9876.jpg`
- 说明:
  - `num_18`: OCR识别的号码是 18
  - `conf_0.9876`: 识别置信度是 0.9876
  - 仅当成功识别到号码时才会保存

## 识别流程说明

对于每个 tracklet，系统会按照以下步骤进行处理：

1. **裁剪人物 → NAFNet 去模糊**
   - 从原始帧中裁剪出人物区域
   - 使用 NAFNet 模型进行去模糊处理

2. **姿态估计 → 可读性判断**
   - 使用 ViTPose 进行关键点检测
   - 根据关键点判断号码是否可读
   - **保存**: `readability_analysis/{track_id}/{track_id}_frame_{frame_id}_{readable|unreadable}.jpg`
   - 如果不可读，流程在此结束

3. **截取背部区域**
   - 根据肩膀和髋部关键点截取背部
   - **保存**: `back_regions/{track_id}/{track_id}_frame_{frame_id}_back.jpg`

4. **YOLO 检测号码区域**
   - 在背部区域中检测号码位置

5. **PARSeq OCR 识别**
   - 识别号码内容和置信度
   - **保存**: `number_regions/{track_id}/{track_id}_frame_{frame_id}_num_{number}_conf_{conf}.jpg`

## 识别频率控制

- 每 20 帧识别一次
- 每个 tracklet 最多识别 10 次
- 号码确认后不再识别

## 号码确认规则

- 同一号码至少出现 2 次
- 每次识别置信度 ≥ 0.995
- 确认后会在终端打印: `[CONFIRMED] Track {id}: number={num}`

## 修改的文件

### 1. `tracker/number_pipeline.py`
- 添加 `visualize_readability_simple()`: 可视化可读性分析
- 修改 `recognize_number_v2()`: 添加 `save_root` 参数，保存中间结果

### 2. `tracker/Deep_EIoU.py`
- `STrack.__init__`: 添加 `self.number_conf` 属性
- `STrack.try_recognize_and_vote()`: 添加 `save_root` 参数
- `STrack.activate/update/re_activate`: 添加 `save_root` 参数并传递
- `Deep_EIoU.__init__`: 添加 `self.save_root` 属性
- `Deep_EIoU.update()`: 所有 track 更新调用都传入 `save_root`

### 3. `tools/demo.py`
- 在创建 tracker 后设置 `tracker.save_root = save_folder`
- 修复重复创建 tracker 的问题
- 确保使用 `t.number_conf` 显示置信度

## 使用方法

运行追踪程序即可：

```bash
python tools/demo.py --path /path/to/video.mp4
```

所有分析结果会自动保存到 `YOLOX_outputs/yolox_x_ch_sportsmot/track_vis/{timestamp}/` 目录下。

## 调试建议

1. **检查可读性判断**: 查看 `readability_analysis/` 中的图片
   - 绿色边框 = 可读，应该能看到背部区域和号码区域
   - 红色边框 = 不可读，检查是否符合预期

2. **检查背部区域**: 查看 `back_regions/` 中的图片
   - 确认背部区域是否截取正确
   - 是否包含了号码区域

3. **检查号码识别**: 查看 `number_regions/` 中的图片
   - 文件名中包含识别结果和置信度
   - 对比图片内容和识别结果是否一致

4. **查看终端输出**: 
   - `[OCR]` 日志显示每次识别结果
   - `[CONFIRMED]` 日志显示号码确认
   - `[Skip]` 日志显示被跳过的帧

## 注意事项

1. 保存功能会占用磁盘空间，建议定期清理
2. 每 20 帧保存一次，不会保存所有帧
3. 只保存可读的背部和号码区域，不可读的只保存可读性分析结果
4. 文件夹会自动创建，无需手动创建
