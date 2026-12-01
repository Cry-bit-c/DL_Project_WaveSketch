"""
transformer_net.py

改动说明：
  1. [新增] WaveletHighFreq 模块：
             用真正的 2D 小波变换（db1/Haar）提取 LH+HL+HH 三个高频子带，
             替换原有的 AvgPool 差分近似方案。
             小波滤波器固定（requires_grad=False），
             后接一个 1×1 Conv 将 C*3 → C 通道压缩，权重可学习。
  2. [改造] TransformerNet._extract_high_frequency 替换为 WaveletHighFreq
  3. [保留] CBAM / ConvNeXtBlock / ResidualBlock / UNet Concat 融合逻辑全部不变
  4. [依赖] 需要 pywt（pip install PyWavelets）和 util/wavelet.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from util import wavelet as wavelet_utils


# ═══════════════════════════════════════════════════════════════
# ① CBAM 模块
# ═══════════════════════════════════════════════════════════════

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        bottleneck = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, bottleneck, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(bottleneck, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ═══════════════════════════════════════════════════════════════
# ② WaveletHighFreq 模块
# ═══════════════════════════════════════════════════════════════

class WaveletHighFreq(nn.Module):
    """
    用真正的 2D 离散小波变换提取高频子带（LH + HL + HH）。

    流程：
      输入  [B, C, H, W]
        ↓  pad 保证 H/W 为偶数
        ↓  wavelet_2d_transform → [B, C, 4, H/2, W/2]
        ↓  取子带 1,2,3（LH/HL/HH）→ reshape [B, C*3, H/2, W/2]
        ↓  1×1 Conv（C*3 → C，可学习）压缩回原通道数
        ↓  最近邻上采样回 [B, C, H, W]，与编码器特征尺寸对齐

    设计原则：
      - 小波滤波器固定（requires_grad=False），保留严格的数学意义
      - 1×1 Conv 可学习，让网络自适应地加权三个高频子带
      - 上采样放在模块内部，外部 UNet concat 逻辑无需修改
    """
    def __init__(self, channels: int, wt_type: str = 'db1'):
        super().__init__()
        self.channels = channels

        # 小波滤波器：固定，不参与梯度更新
        wt_filter, _ = wavelet_utils.create_2d_wavelet_filter(
            wt_type, channels, channels, torch.float
        )
        self.register_buffer('wt_filter', wt_filter)  # 随模型保存，不参与优化

        # 1×1 Conv：C*3 → C，可学习，融合三个高频子带
        self.compress = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.ReLU(),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.compress[0].weight, mode='fan_out', nonlinearity='relu')


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # ── pad 保证 H/W 为偶数（与 Hbranch 一致）──────────────
        pad_h = H % 2
        pad_w = W % 2
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        # ── 小波变换 → [B, C, 4, H/2, W/2] ────────────────────
        coeffs = wavelet_utils.wavelet_2d_transform(x, self.wt_filter)

        # ── 取高频子带 LH/HL/HH（索引 1,2,3）──────────────────
        # coeffs[:,:,0,:,:] = LL（低频，丢弃）
        hf = coeffs[:, :, 1:, :, :]                          # [B, C, 3, H/2, W/2]
        hf = hf.reshape(B, C * 3, coeffs.shape[3], coeffs.shape[4])  # [B, C*3, H/2, W/2]

        # ── 1×1 Conv 融合子带 → [B, C, H/2, W/2] ───────────────
        hf = self.compress(hf)

        # ── 上采样回原尺寸，对齐编码器特征 ──────────────────────
        hf = F.interpolate(hf, size=(H, W), mode='nearest')  # [B, C, H, W]

        return hf


# ═══════════════════════════════════════════════════════════════
# ③ ConvNeXt Block
# ═══════════════════════════════════════════════════════════════

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv  = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm    = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act     = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        return residual + x


# ═══════════════════════════════════════════════════════════════
# ④ ResidualBlock
# ═══════════════════════════════════════════════════════════════
class ResidualBlock(nn.Module):
    """
    use_cbam      : CBAM 在残差分支末尾，shortcut 绕过（原版，训练稳定）
    use_cbam_post : CBAM 在 shortcut 相加之后，作用于完整特征（软掩码更强）
    两个开关互斥，use_cbam_post 优先级更高
    """
    def __init__(self, channels: int,
                 use_cbam: bool = False,
                 use_cbam_post: bool = False):
        super().__init__()
        self.conv1 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in1   = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in2   = nn.InstanceNorm2d(channels, affine=True)
        self.relu  = nn.ReLU()

        self.use_cbam_post = use_cbam_post
        # 两种位置都用同一个 CBAM 结构，区别只在 forward 里的调用位置
        if use_cbam_post:
            self.cbam = CBAM(channels)
        elif use_cbam:
            self.cbam = CBAM(channels)
        else:
            self.cbam = None

    def forward(self, x):
        residual = x
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))

        if self.cbam is not None and not self.use_cbam_post:
            out = self.cbam(out)        
        out = out + residual            # shortcut 相加

        if self.cbam is not None and self.use_cbam_post:
            out = self.cbam(out)        # 相加之后，作用于完整特征

        return out


# ═══════════════════════════════════════════════════════════════
# ⑤ 基础层
# ═══════════════════════════════════════════════════════════════

class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        self.reflection_pad = nn.ReflectionPad2d(kernel_size // 2)
        self.conv2d         = nn.Conv2d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        return self.conv2d(self.reflection_pad(x))


class UpsampleConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, upsample=None):
        super().__init__()
        self.upsample       = upsample
        self.reflection_pad = nn.ReflectionPad2d(kernel_size // 2)
        self.conv2d         = nn.Conv2d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        if self.upsample:
            x = F.interpolate(x, mode='nearest', scale_factor=self.upsample)
        return self.conv2d(self.reflection_pad(x))


# ═══════════════════════════════════════════════════════════════
# ⑥ TransformerNet 主网络
# ═══════════════════════════════════════════════════════════════

class TransformerNet(nn.Module):
    """
    改动：
      use_hf_skip=True 时，高频提取从 AvgPool 差分升级为 WaveletHighFreq，
      其余结构（UNet Concat 融合、hf_fuse 双卷积）完全不变。
    """
    def __init__(self,
                 use_cbam:     bool = False,
                 use_cbam_post: bool = False,
                 use_convnext: bool = False,
                 use_hf_skip:  bool = False,
                 wt_type:      str  = 'db1'):
        super().__init__()
        self.use_hf_skip = use_hf_skip

        # ── Encoder ──────────────────────────────────────────────
        self.conv1 = ConvLayer(3,  32,  kernel_size=9, stride=1)
        self.in1   = nn.InstanceNorm2d(32,  affine=True)
        self.conv2 = ConvLayer(32, 64,  kernel_size=3, stride=2)
        self.in2   = nn.InstanceNorm2d(64,  affine=True)
        self.conv3 = ConvLayer(64, 128, kernel_size=3, stride=2)
        self.in3   = nn.InstanceNorm2d(128, affine=True)

        # ── Bottleneck ───────────────────────────────────────────
        # def make_block(dim):
        #     return ConvNeXtBlock(dim) if use_convnext else ResidualBlock(dim, use_cbam=use_cbam)
        def make_block(dim):
            if use_convnext:
                return ConvNeXtBlock(dim)
            else:
                return ResidualBlock(dim,use_cbam=use_cbam,use_cbam_post=use_cbam_post)

        self.res1 = make_block(128)
        self.res2 = make_block(128)
        self.res3 = make_block(128)
        self.res4 = make_block(128)
        self.res5 = make_block(128)

        # ── Decoder ──────────────────────────────────────────────
        self.deconv1 = UpsampleConvLayer(128, 64, kernel_size=3, stride=1, upsample=2)
        self.in4     = nn.InstanceNorm2d(64, affine=True)
        self.deconv2 = UpsampleConvLayer(64,  32, kernel_size=3, stride=1, upsample=2)
        self.in5     = nn.InstanceNorm2d(32, affine=True)
        self.deconv3 = ConvLayer(32, 3, kernel_size=9, stride=1)
        self.relu    = nn.ReLU()

        # ── 高频提取 + UNet 融合模块 ──────────────────────────────
        if use_hf_skip:
            
            # 以下两行注释掉的代码 是在单小波基的实验中使用，小波基类型由传入的参数控制
            # self.hf_extractor_e2 = WaveletHighFreq(64,  wt_type=wt_type)
            # self.hf_extractor_e1 = WaveletHighFreq(32,  wt_type=wt_type)
            self.hf_extractor_e2 = WaveletHighFreq(64,  wt_type='db1')
            self.hf_extractor_e1 = WaveletHighFreq(32,  wt_type='db2')

            # UNet Concat 融合：双卷积（通道数与之前完全一致）
            self.hf_fuse2 = nn.Sequential(
                nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(64, affine=True), nn.ReLU(),
                nn.Conv2d(64,  64, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(64, affine=True), nn.ReLU(),
            )
            self.hf_fuse1 = nn.Sequential(
                nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(32, affine=True), nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(32, affine=True), nn.ReLU(),
            )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # ── Encoder ──────────────────────────────────────────────
        e1 = self.relu(self.in1(self.conv1(X)))    # [B,  32, H,   W  ]
        e2 = self.relu(self.in2(self.conv2(e1)))   # [B,  64, H/2, W/2]
        e3 = self.relu(self.in3(self.conv3(e2)))   # [B, 128, H/4, W/4]

        # ── 高频提取（Bottleneck 前，保留最原始边缘信息）─────────
        if self.use_hf_skip:
            # 小波高频提取，输出尺寸与 e2/e1 完全一致
            hf_e2 = self.hf_extractor_e2(e2)      # [B,  64, H/2, W/2]
            hf_e1 = self.hf_extractor_e1(e1)      # [B,  32, H,   W  ]

        # ── Bottleneck ───────────────────────────────────────────
        y = self.res1(e3)
        y = self.res2(y)
        y = self.res3(y)
        y = self.res4(y)
        y = self.res5(y)

        # ── Decoder + UNet Concat ─────────────────────────────────
        y = self.relu(self.in4(self.deconv1(y)))   # [B, 64, H/2, W/2]
        if self.use_hf_skip:
            # y = self.hf_fuse2(torch.cat([y, hf_e2], dim=1))  # concat→128, fuse→64
            # 对齐 decoder y 的实际尺寸，消除奇数尺寸导致的 ±1 像素偏差
            hf_e2 = F.interpolate(hf_e2, size=(y.shape[2], y.shape[3]), mode='nearest')
            y = self.hf_fuse2(torch.cat([y, hf_e2], dim=1))

        y = self.relu(self.in5(self.deconv2(y)))   # [B, 32, H, W]
        if self.use_hf_skip:
            # y = self.hf_fuse1(torch.cat([y, hf_e1], dim=1))  # concat→64,  fuse→32
            # 同上，对齐第二层 decoder 的实际尺寸
            hf_e1 = F.interpolate(hf_e1, size=(y.shape[2], y.shape[3]), mode='nearest')
            y = self.hf_fuse1(torch.cat([y, hf_e1], dim=1))

        return self.deconv3(y)