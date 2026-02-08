import os
os.environ['TORCH_LOAD_WEIGHTS_ONLY'] = '0'

import sys
from PIL import Image

# 必须在导入 torch 之前设置环境变量
import torch

# 只添加安全全局变量，不使用猴子补丁
import torch.serialization
torch.serialization.add_safe_globals([getattr, torch.optim.swa_utils.SWALR])

PARSEQ_ROOT = "/home/soft/Deep-EIoU-main/parseq"
if os.path.exists(PARSEQ_ROOT):
    sys.path.append(PARSEQ_ROOT)

from strhub.models.utils import load_from_checkpoint, create_model
from strhub.data.module import SceneTextDataModule

PARSEQ_IMG_TRANSFORM = None
PARSEQ = None
DEVICE = 'cuda:0'



img_path = sys.argv[1]
# img_path = "/home/soft/Deep-EIoU-main/Deep-EIoU/testnumber18.png"
img = Image.open(img_path).convert('RGB')

PARSEQ = create_model(
    # 'baudm/parseq',
    'parseq',
    pretrained=True
).to(DEVICE).eval()
# MODEL_PATH = "/home/soft/Deep-EIoU-main/parseq/outputs/parseq/2026-01-21_08-06-17/checkpoints/last.ckpt"
# PARSEQ = load_from_checkpoint(MODEL_PATH).to(DEVICE).eval()
PARSEQ_IMG_TRANSFORM = SceneTextDataModule.get_transform(PARSEQ.hparams.img_size)


# 预处理 + batch 维度
img_tensor = PARSEQ_IMG_TRANSFORM(img).unsqueeze(0).to(DEVICE)

# 推理
with torch.no_grad():
    logits = PARSEQ(img_tensor)
pred = logits.softmax(-1)

# 解码
label, confidence = PARSEQ.tokenizer.decode(pred)
# print(f"decode结果:{PARSEQ.tokenizer.decode(pred)}")

text = label[0]
conf = confidence[0].mean().item()

print(f"{text} {conf:.4f}")


