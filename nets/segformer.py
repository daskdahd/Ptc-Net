# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

from .backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5

# 使用相对导入或绝对路径导入
try:
    from ..MyBlcok import TransformerEncoderLayer_TSSA, ContextGuidedFusion
except ImportError:
    # 如果相对导入失败，使用绝对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from MyBlcok import TransformerEncoderLayer_TSSA, ContextGuidedFusion



class MLP(nn.Module):
    """
    Linear Embedding
    """
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x
    
class ConvModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=0, g=1, act=True):
        super(ConvModule, self).__init__()
        self.conv   = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn     = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act    = nn.ReLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))

class SegFormerHead(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """
    def __init__(self, num_classes=20, in_channels=[32, 64, 160, 256], embedding_dim=768, dropout_ratio=0.1, use_tssa=True, use_cgf_fusion=True):
        super(SegFormerHead, self).__init__()
        self.use_tssa = use_tssa
        self.use_cgf_fusion = use_cgf_fusion
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels

        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        if self.use_tssa:
            # 针对深层全局语义赋予强注意力(c4与c3)
            self.tssa_c4 = TransformerEncoderLayer_TSSA(c1=c4_in_channels, cm=c4_in_channels * 4)
            self.tssa_c3 = TransformerEncoderLayer_TSSA(c1=c3_in_channels, cm=c3_in_channels * 4)

            # 最终的统一注意力
            self.tssa_fuse = TransformerEncoderLayer_TSSA(c1=embedding_dim, cm=embedding_dim*4)

        # 使用一个深层级联的融合模块而不是直接拼接
        self.fuse_34 = ConvModule(c1=embedding_dim*2, c2=embedding_dim, k=1)
        self.fuse_all = ConvModule(c1=embedding_dim*3, c2=embedding_dim, k=1)

        # ---- 融合模块：支持两种模式 ----
        if self.use_cgf_fusion:
            # 方案B2：DWConv混合路径（精度高，FPS中等）
            self.cgf_fusion = ContextGuidedFusion(in_channels=embedding_dim*4, 
                                                  out_channels=embedding_dim, 
                                                  reduction=16, 
                                                  dilation=2)
        else:
            # 简单融合：仅用Conv1x1拼接（速度快，精度低）
            self.cgf_fusion = nn.Sequential(
                nn.Conv2d(embedding_dim*4, embedding_dim, 1, bias=False),
                nn.BatchNorm2d(embedding_dim),
                nn.SiLU(inplace=True)
            )

        self.linear_pred    = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.dropout        = nn.Dropout2d(dropout_ratio)
    
    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        ############## MLP decoder on C1-C4 ###########
        n, _, h, w = c4.shape
        
        _c4 = self.linear_c4(c4).permute(0,2,1).reshape(n, -1, c4.shape[2], c4.shape[3])
        
        _c4 = F.interpolate(_c4, size=c1.size()[2:], mode='bilinear', align_corners=False)

        _c3 = self.linear_c3(c3).permute(0,2,1).reshape(n, -1, c3.shape[2], c3.shape[3])
        
        _c3 = F.interpolate(_c3, size=c1.size()[2:], mode='bilinear', align_corners=False)

        _c2 = self.linear_c2(c2).permute(0,2,1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c2 = F.interpolate(_c2, size=c1.size()[2:], mode='bilinear', align_corners=False)

        _c1 = self.linear_c1(c1).permute(0,2,1).reshape(n, -1, c1.shape[2], c1.shape[3])

        # ---- Plan A：融合 c1-c4 所有层级的特征 ----
        _c = self.cgf_fusion(torch.cat([_c4, _c3, _c2, _c1], dim=1))  # embedding_dim*4 → embedding_dim

        # ---- 在这里使用 TSSA 进行跨尺度特征的细化 ----
        if self.use_tssa:
            _c = self.tssa_fuse(_c)

        x = self.dropout(_c)
        x = self.linear_pred(x)

        return x

class SegFormer(nn.Module):
    def __init__(self, num_classes = 21, phi = 'b0', pretrained = False, use_epgo = True, use_tssa = True, use_cgf_fusion = True):
        super(SegFormer, self).__init__()
        self.in_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.backbone   = {
            'b0': mit_b0, 'b1': mit_b1, 'b2': mit_b2,
            'b3': mit_b3, 'b4': mit_b4, 'b5': mit_b5,
        }[phi](pretrained, use_epgo)
        self.embedding_dim   = {
            'b0': 256, 'b1': 256, 'b2': 768,
            'b3': 768, 'b4': 768, 'b5': 768,
        }[phi]
        self.decode_head = SegFormerHead(num_classes, self.in_channels, self.embedding_dim, use_tssa=use_tssa, use_cgf_fusion=use_cgf_fusion)

    def forward(self, inputs):
        H, W = inputs.size(2), inputs.size(3)
        
        x = self.backbone.forward(inputs)
        x = self.decode_head.forward(x)
        
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)
        return x
