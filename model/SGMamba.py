import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from mamba_ssm import Mamba


# ---------------------- LayerNorm ----------------------
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        else:
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]
            return x


# ---------------------- DSCA ----------------------
class DSCA(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        self.reduction = reduction

        def se_block():
            return nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Conv3d(channels, channels // reduction, 1),
                nn.ReLU(inplace=True),
                nn.Conv3d(channels // reduction, channels, 1),
                nn.Sigmoid(),
            )

        self.se_forward = se_block()
        self.se_reverse = se_block()
        self.se_slice = se_block()

        self.weight_net = nn.Sequential(
            nn.Conv3d(channels * 3, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // 4, 3, 1),
            nn.Softmax(dim=1),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        forward_attn = self.se_forward(x)
        reverse_attn = self.se_reverse(x.flip(2)).flip(2)
        slice_attn = self.se_slice(x.transpose(2, 4)).transpose(2, 4)
        all_attn = torch.cat([forward_attn, reverse_attn, slice_attn], dim=1)
        weights = self.weight_net(all_attn)
        w1, w2, w3 = weights.chunk(3, dim=1)
        fused_attn = w1 * forward_attn + w2 * reverse_attn + w3 * slice_attn
        return x + self.gamma * (x * fused_attn)


# ---------------------- Semantic Guided Attention ----------------------
class SemanticGuidedAttention(nn.Module):
    def __init__(self, in_channels, guide_channels=4):
        super().__init__()
        self.semantic_proj = nn.Sequential(
            nn.Conv3d(in_channels, guide_channels, 3, padding=1),
            nn.GroupNorm(4, guide_channels),
            nn.GELU(),
            nn.Conv3d(guide_channels, guide_channels, 3, padding=1),
            nn.GroupNorm(4, guide_channels),
            nn.GELU(),
            nn.Conv3d(guide_channels, 1, 1),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Conv3d(in_channels, in_channels * 2, 3, padding=1),
            nn.GroupNorm(8, in_channels * 2),
            nn.GELU(),
            nn.Conv3d(in_channels * 2, in_channels, 1),
            nn.GroupNorm(4, in_channels),
            nn.GELU(),
            nn.Conv3d(in_channels, in_channels, 1),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        guide_mask = self.semantic_proj(x)
        guided_feature = x * guide_mask
        fused_feature = self.fusion(guided_feature)
        return x + self.gamma * fused_feature


# ---------------------- 3D-Win----------------------
class WindowAttention3D(nn.Module):
    def __init__(self, dim, window_size=8, num_heads=4):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, C, D, H, W = x.shape
        assert D % self.window_size == 0 and H % self.window_size == 0 and W % self.window_size == 0
        x = x.permute(0, 2, 3, 4, 1)
        x = x.view(B,
                   D // self.window_size, self.window_size,
                   H // self.window_size, self.window_size,
                   W // self.window_size, self.window_size,
                   C)
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        x = x.view(-1, self.window_size, self.window_size, self.window_size, C)

        qkv = self.qkv(x).view(-1, self.window_size ** 3, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(-1, self.window_size, self.window_size, self.window_size, C)

        x = self.proj(x)
        x = x.view(B, D, H, W, C).permute(0, 4, 1, 2, 3)
        return x


# ---------------------- GLCFB  ----------------------
class GLCFB(nn.Module):
    """Local-Global Context Fusion Block"""
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.local_conv = nn.Conv3d(in_channels, in_channels, 3, padding=1)
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(in_channels, in_channels // reduction, 1),
            nn.GELU(),
            nn.Conv3d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid(),
        )
        self.dwconv = nn.Conv3d(in_channels, in_channels, 5, padding=2, groups=in_channels)
        self.norm = nn.InstanceNorm3d(in_channels)
        self.act = nn.GELU()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        local_feat = self.local_conv(x)
        global_feat = self.fc(self.global_pool(x))
        fusion = self.dwconv(local_feat * global_feat)
        fusion = self.act(self.norm(fusion))
        return x + self.gamma * fusion


# ---------------------- Mamba Layer ----------------------
class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2,
                 use_window_attn=True, use_dsca=True, use_sga=False):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.use_window_attn = use_window_attn
        self.use_dsca = use_dsca
        self.use_sga = use_sga
        if use_window_attn:
            self.window_attn = WindowAttention3D(dim)
        if use_dsca:
            self.dsca = DSCA(dim)
        if use_sga:
            self.sga = SemanticGuidedAttention(dim, guide_channels=4)

    def mamba_forward(self, x):
        B, C = x.shape[:2]
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)
        x_out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)
        return x_out

    def forward(self, x):
        x_skip = x
        out_axial = self.mamba_forward(x)
        out_coronal = self.mamba_forward(x.transpose(2, 3)).transpose(2, 3)
        out_sagittal = self.mamba_forward(x.transpose(2, 4)).transpose(2, 4)

        if self.use_dsca:
            out_axial = self.dsca(out_axial)
            out_coronal = self.dsca(out_coronal)
            out_sagittal = self.dsca(out_sagittal)

        out = (out_axial + out_coronal + out_sagittal) / 3.0
        out = out + x_skip

        if self.use_window_attn:
            out = out + self.window_attn(out)
        if self.use_sga:
            out = self.sga(out)
        return out


# ---------------------- Mamba Encoder ----------------------
class MambaEncoder(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384],
                 use_window_attn=True, use_dsca=True, use_sga=False):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3))
        self.downsample_layers.append(stem)

        for i in range(3):
            downsample = nn.Sequential(
                nn.InstanceNorm3d(dims[i]),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2)
            )
            self.downsample_layers.append(downsample)

        self.stages, self.glcfbs = nn.ModuleList(), nn.ModuleList()
        for i in range(4):
            self.glcfbs.append(GLCFB(dims[i]))
            stage = nn.Sequential(
                *[MambaLayer(dim=dims[i],
                             use_window_attn=use_window_attn,
                             use_dsca=use_dsca,
                             use_sga=use_sga)
                  for _ in range(depths[i])]
            )
            self.stages.append(stage)

        self.mlps = nn.ModuleList([nn.InstanceNorm3d(dims[i]) for i in range(4)])
        self.out_indices = [0, 1, 2, 3]

    def forward_features(self, x):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.glcfbs[i](x)  #GLCFB模块调用
            x = self.stages[i](x)
            x_out = self.mlps[i](x)
            outs.append(x_out)
        return tuple(outs)

    def forward(self, x):
        return self.forward_features(x)


# ---------------------- SGMamba ----------------------
class SGMamba(nn.Module):
    def __init__(self, in_chans=1, out_chans=13, depths=[2, 2, 2, 2],
                 feat_size=[48, 96, 192, 384],
                 norm_name="instance", res_block=True,
                 use_window_attn=True, use_dsca=True, use_sga=False):
        super().__init__()
        self.vit = MambaEncoder(in_chans, depths, feat_size,
                                use_window_attn=use_window_attn,
                                use_dsca=use_dsca,
                                use_sga=use_sga)
        spatial_dims = 3
        self.encoder1 = UnetrBasicBlock(spatial_dims, in_chans, feat_size[0], 3, 1, norm_name, res_block)
        self.encoder2 = UnetrBasicBlock(spatial_dims, feat_size[0], feat_size[1], 3, 1, norm_name, res_block)
        self.encoder3 = UnetrBasicBlock(spatial_dims, feat_size[1], feat_size[2], 3, 1, norm_name, res_block)
        self.encoder4 = UnetrBasicBlock(spatial_dims, feat_size[2], feat_size[3], 3, 1, norm_name, res_block)
        self.encoder5 = UnetrBasicBlock(spatial_dims, feat_size[3], feat_size[3], 3, 1, norm_name, res_block)

        self.decoder5 = UnetrUpBlock(spatial_dims, feat_size[3], feat_size[3], 3, 2, norm_name, res_block)
        self.decoder4 = UnetrUpBlock(spatial_dims, feat_size[3], feat_size[2], 3, 2, norm_name, res_block)
        self.decoder3 = UnetrUpBlock(spatial_dims, feat_size[2], feat_size[1], 3, 2, norm_name, res_block)
        self.decoder2 = UnetrUpBlock(spatial_dims, feat_size[1], feat_size[0], 3, 2, norm_name, res_block)
        self.decoder1 = UnetrBasicBlock(spatial_dims, feat_size[0], feat_size[0], 3, 1, norm_name, res_block)

        if use_sga:
            self.sga = SemanticGuidedAttention(feat_size[0])

        self.out = UnetOutBlock(spatial_dims, feat_size[0], out_chans)

    def forward(self, x_in):
        outs = self.vit(x_in)
        enc1 = self.encoder1(x_in)
        enc2 = self.encoder2(outs[0])
        enc3 = self.encoder3(outs[1])
        enc4 = self.encoder4(outs[2])
        enc_hidden = self.encoder5(outs[3])
        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        if hasattr(self, "sga"):
            dec0 = self.sga(dec0)
        out = self.decoder1(dec0)
        return self.out(out)
