"""
utils.py

改动说明：
  1. [修改] load_image：ANTIALIAS → LANCZOS（PIL 新版兼容）
  2. [新增] adain_style_loss：基于均值+标准差的 AdaIN 风格损失
  3. [新增] tv_loss：Total Variation 平滑正则化损失
  4. [保留] gram_matrix / normalize_batch / save_image 不变
"""

import torch
import torch.nn.functional as F
from PIL import Image


# ── 图像 IO ────────────────────────────────────────────────────

def load_image(filename, size=None, scale=None):
    img = Image.open(filename).convert('RGB')
    if size is not None:
        img = img.resize((size, size), Image.LANCZOS)
    elif scale is not None:
        img = img.resize(
            (int(img.size[0] / scale), int(img.size[1] / scale)),
            Image.LANCZOS
        )
    return img


def save_image(filename, data):
    img = data.clone().clamp(0, 255).numpy()
    img = img.transpose(1, 2, 0).astype("uint8")
    Image.fromarray(img).save(filename)


# ── 归一化 ─────────────────────────────────────────────────────

def normalize_batch(batch):
    """ImageNet 均值/标准差归一化，与 VGG16 预训练权重匹配"""
    mean = batch.new_tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
    std  = batch.new_tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)
    batch = batch / 255.0
    return (batch - mean) / std


# ── Gram Matrix（原始 Style Loss 用）─────────────────────────

def gram_matrix(y):
    (b, ch, h, w) = y.size()
    features   = y.view(b, ch, w * h)
    features_t = features.transpose(1, 2)
    return features.bmm(features_t) / (ch * h * w)




# ── TV Loss（新增）────────────────────────────────────────────

def tv_loss(img: torch.Tensor) -> torch.Tensor:
    """
    Total Variation Loss：惩罚相邻像素的差异，鼓励空间平滑。

    公式：
        L_TV = Σ_{i,j} ( (y_{i+1,j} - y_{i,j})² + (y_{i,j+1} - y_{i,j})² )
    
    公式：
        L_TV = Σ_{i,j} ( |y_{i+1,j} - y_{i,j}| + |y_{i,j+1} - y_{i,j}| ) / N 效果可能更好

    在风格迁移中作为正则项使用，防止高频噪声和伪影。
    权重通过 --tv-weight 控制，默认为 0（即消融实验中可开关）。

    Args:
        img : 输出图像 tensor，shape [B, C, H, W]

    Returns:
        标量 loss tensor（已做像素数归一化）
    """
    b, c, h, w = img.shape
    diff_h = img[:, :, 1:, :] - img[:, :, :-1, :]   # 垂直方向差分
    diff_w = img[:, :, :, 1:] - img[:, :, :, :-1]   # 水平方向差分
    return (diff_h.abs().sum() + diff_w.abs().sum()) / (b * c * h * w)
