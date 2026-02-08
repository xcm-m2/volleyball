import torch
from strhub.models.utils import create_model
from strhub.data.module import SceneTextDataModule
import sys
from PIL import Image
import os



PARSEQ_IMG_TRANSFORM = None
PARSEQ = None
DEVICE = 'cuda:0'


# PARSEQ_ROOT = "/home/soft/Deep-EIoU-main/Deep-EIoU"  # <--- 请修改这里 !!!
# if os.path.exists(PARSEQ_ROOT):
#     sys.path.append(PARSEQ_ROOT)
# img_path = sys.argv[1]
img_path = "/home/soft/Deep-EIoU-main/Deep-EIoU/debug_images/number_box_4b6fe8f3.jpg"
img = Image.open(img_path).convert('RGB')

PARSEQ = create_model(
    # 'baudm/parseq',
    'parseq',
    pretrained=True
).to(DEVICE).eval()
PARSEQ_IMG_TRANSFORM = SceneTextDataModule.get_transform(PARSEQ.hparams.img_size)


# 预处理 + batch 维度
img_tensor = PARSEQ_IMG_TRANSFORM(img).unsqueeze(0).to(DEVICE)

# 推理
logits = PARSEQ(img_tensor)
pred = logits.softmax(-1)

# 解码
label, confidence = PARSEQ.tokenizer.decode(pred)

text = label[0]
conf = confidence[0].mean().item()

print(f"{text}")


