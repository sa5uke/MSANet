import torch
import torch.nn as nn
import torch.nn.functional as F
from model.Spatial import Spatial
from model.Flow import Flow
from model.Depth import Depth
from torchvision.transforms import Resize


def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class REM(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(REM, self).__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2d(4 * out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)

        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))

        x = self.relu(x_cat + self.conv_res(x))
        return x

class out_block(nn.Module):
    def __init__(self, infilter,sig=False):
        super(out_block, self).__init__()
        self.conv1 = nn.Sequential(
            *[nn.Conv2d(infilter, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True)])
        if sig==False:
            self.conv2 = nn.Conv2d(64, 1, 1)
        else:
            self.conv2 = nn.Sequential(nn.Conv2d(64, 1, 1),nn.Sigmoid())


    def forward(self, x, H, W):
        x = F.interpolate(self.conv1(x), (H, W), mode='bilinear', align_corners=True)
        return self.conv2(x)
    
class weighted_out_block(nn.Module):
    def __init__(self, infilter,outfilter,sig=False):
        super(weighted_out_block, self).__init__()
        self.conv1 = nn.Sequential(
            *[nn.Conv2d(infilter, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True)])
        if sig==False:
            self.conv2 = nn.Conv2d(64, outfilter, 1)
        else:
            self.conv2 = nn.Sequential(nn.Conv2d(64, outfilter, 1),nn.Sigmoid())


    def forward(self, x, H, W):
        x = F.interpolate(self.conv1(x), (H, W), mode='bilinear', align_corners=True)
        return self.conv2(x)


class decoder_stage(nn.Module):
    def __init__(self, infilter, midfilter, outfilter):
        super(decoder_stage, self).__init__()
        self.layer = nn.Sequential(
            *[nn.Conv2d(infilter, midfilter, 3, padding=1, bias=False), nn.BatchNorm2d(midfilter),
              nn.ReLU(inplace=True),
              nn.Conv2d(midfilter, midfilter, 3, padding=1, bias=False), nn.BatchNorm2d(midfilter),
              nn.ReLU(inplace=True),
              nn.Conv2d(midfilter, outfilter, 3, padding=1, bias=False), nn.BatchNorm2d(outfilter),
              nn.ReLU(inplace=True)])

    def forward(self, x):
        return self.layer(x)


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return self.relu(x)


class TransBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, upsample=None, **kwargs):
        super(TransBasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, inplanes)
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.relu = nn.ReLU(inplace=True)
        if upsample is not None and stride != 1:
            self.conv2 = nn.ConvTranspose2d(inplanes, planes,
                                            kernel_size=3, stride=stride, padding=1,
                                            output_padding=1, bias=False)
        else:
            self.conv2 = conv3x3(inplanes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.upsample = upsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.upsample is not None:
            residual = self.upsample(x)

        out += residual
        out = self.relu(out)

        return out


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = max_out
        x = self.conv1(x)
        return self.sigmoid(x)

class PSF(nn.Module):
    def __init__(self, outfilter):
        super(PSF, self).__init__()
        self.decoder5 = decoder_stage(64, 128, 64)  #
        self.decoder4 = decoder_stage(128, 128, 64)  #
        self.decoder3 = decoder_stage(128, 128, 64)  #
        self.decoder2 = decoder_stage(128, 128, 64)  #
        self.decoder1 = decoder_stage(128, 128, 64)  #

        # self.out5 = weighted_out_block(64, outfilter, sig=True)
        # self.out4 = weighted_out_block(64, outfilter, sig=True)
        # self.out3 = weighted_out_block(64, outfilter, sig=True)
        # self.out2 = weighted_out_block(64, outfilter, sig=True)
        self.out1 = weighted_out_block(64, outfilter, sig=True)

    def forward(self, fd):
        out1, out2, out3, out4, out5 = fd[0],fd[1],fd[2],fd[3],fd[4]
        feature5 = self.decoder5(out5)
        feature4 = self.decoder4(torch.cat([feature5, out4], 1))
        B, C, H, W = out3.size()
        feature3 = self.decoder3(
            torch.cat((F.interpolate(feature4, (H, W), mode='bilinear', align_corners=True), out3), 1))
        B, C, H, W = out2.size()
        feature2 = self.decoder2(
            torch.cat((F.interpolate(feature3, (H, W), mode='bilinear', align_corners=True), out2), 1))
        B, C, H, W = out1.size()
        feature1 = self.decoder1(
            torch.cat((F.interpolate(feature2, (H, W), mode='bilinear', align_corners=True), out1), 1))

        decoder_out1 = self.out1(feature1, H * 4, W * 4)
        # decoder_out2 = self.out2(feature2, H * 4, W * 4)
        # decoder_out3 = self.out3(feature3, H * 4, W * 4)
        # decoder_out4 = self.out4(feature4, H * 4, W * 4)
        # decoder_out5 = self.out5(feature5, H * 4, W * 4)

        return decoder_out1

# CoA
class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class CoordinateAttention(nn.Module):
    def __init__(self, inp, oup, reduction=1):
        super(CoordinateAttention, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        # out = identity * a_w * a_h
        out = a_w * a_h
        return out


class UIM(nn.Module):
    def __init__(self, in_planes):
        super(UIM, self).__init__()
        self.catconv1 = BasicConv2d(in_planes=in_planes * 2, out_planes=in_planes, kernel_size=3,
                                    padding=1, stride=1)
        self.catconv2 = BasicConv2d(in_planes=in_planes * 4, out_planes=in_planes, kernel_size=3,
                                    padding=1, stride=1)

    def forward(self, input1, input2):
        cat_out = self.catconv1(torch.cat([input1, input2], dim=1))
        mul_out = input1 * input2
        sub_out = input1 - input2
        max_put = torch.maximum(input1, input2)
        interactive_out = self.catconv2(torch.cat([cat_out, mul_out, sub_out, max_put], dim=1))

        return interactive_out
# 空间注意力
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        # 声明卷积核为 3 或 7
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        # 进行相应的same padding填充
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)  # 平均池化
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # 最大池化
        # 拼接操作
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)  # 7x7卷积填充为3，输入通道为2，输出通道为1
        return self.sigmoid(x)

class RFMV(nn.Module):
    def __init__(self):
        super(RFMV, self).__init__()
        self.conv1 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.ca_rgb = CoordinateAttention(64, 64)
        self.ca_depth = CoordinateAttention(64, 64)
        self.ca_flow = CoordinateAttention(64, 64)

        self.sa_rgb = SpatialAttention()
        self.sa_depth = SpatialAttention()
        self.sa_flow = SpatialAttention()

        self.cauim_rd = UIM(64)
        self.cauim_rf = UIM(64)
        self.cauim_df = UIM(64)
        self.sauim_rd = UIM(1)
        self.sauim_rf = UIM(1)
        self.sauim_df = UIM(1)

        self.catconv1 = BasicConv2d(2 * 64, 64, kernel_size=3, stride=1, padding=1)
        self.catconv2 = BasicConv2d(2 * 64, 64, kernel_size=3, stride=1, padding=1)

        self.fuse_auxiliary = UIM(64)
        self.fuse = UIM(64)

    def forward(self, rgb, depth, flow):
        
        rgb_aligned = F.relu(self.bn1(self.conv1(rgb)), inplace=True)
        depth_aligned = F.relu(self.bn2(self.conv2(depth)), inplace=True)
        flow_aligned = F.relu(self.bn3(self.conv3(flow)), inplace=True)

        # 通道注意力
        caatt_rgb = self.ca_rgb(rgb_aligned)
        caatt_depth = self.ca_depth(depth_aligned)
        caatt_flow = self.ca_flow(flow_aligned)

        # 两个模态通道注意力矩阵交叉
        uimca_rd = self.cauim_rd(caatt_rgb, caatt_depth) 
        uimca_rf = self.cauim_rf(caatt_rgb, caatt_flow) 

        depth_afterca = depth_aligned * uimca_rd + depth_aligned * caatt_depth + depth_aligned
        flow_afterca = flow_aligned * uimca_rf + flow_aligned * caatt_flow + flow_aligned
        rgb_afterca_rd = rgb_aligned * uimca_rd + rgb_aligned * caatt_rgb
        rgb_afterca_rf = rgb_aligned * uimca_rf + rgb_aligned * caatt_rgb
        rgb_afterca = self.catconv1(torch.cat([rgb_afterca_rd, rgb_afterca_rf], dim=1)) + rgb_aligned

        # 空间注意力
        saatt_rgb = self.sa_rgb(rgb_afterca)
        saatt_depth = self.sa_depth(depth_afterca)
        saatt_flow = self.sa_flow(flow_afterca)

        # 两个模态空间注意力矩阵交叉
        uimsa_rd = self.sauim_rd(saatt_rgb, saatt_depth)
        uimsa_rf = self.sauim_rf(saatt_rgb, saatt_flow)

        depth_aftersa = depth_afterca * uimsa_rd + depth_afterca * saatt_depth 
        flow_aftersa = flow_afterca * uimsa_rf + flow_afterca * saatt_flow 
        rgb_aftersa_rd = rgb_afterca * uimsa_rd + rgb_afterca * saatt_rgb
        rgb_aftersa_rf = rgb_afterca * uimsa_rf + rgb_afterca * saatt_rgb
        rgb_aftersa = self.catconv2(torch.cat([rgb_aftersa_rd, rgb_aftersa_rf], dim=1))

        depth_out = depth_aftersa + depth_aligned
        flow_out = flow_aftersa + flow_aligned
        rgb_out = rgb_aftersa + rgb_aligned

        # 渐进式融合
        auxiliary = self.fuse_auxiliary(depth_out, flow_out)
        fusion = self.fuse(rgb_out, auxiliary)

        return fusion


class Model(nn.Module):
    def __init__(self, inchannels, mode, spatial_ckpt=None, flow_ckpt=None, depth_ckpt=None):
        super(Model, self).__init__()
        self.spatial_net = Spatial(inchannels, mode)
        self.flow_net = Flow(inchannels, mode)
        self.depth_net = Depth(inchannels, mode)

        
        self.psf_rd = PSF(2)
        self.psf_rf = PSF(2)
        self.psf_rgb = PSF(5)
        self.psf_flo = PSF(5)
        self.psf_dep = PSF(5)

        #融合初步特征
        self.rfdconv1 = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv2 = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv3 = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv4 = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv5 = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)

        #解码初步特征 得到特征1 ->RFM
        self.decoder5 = decoder_stage(64, 128, 64)  #
        self.decoder4 = decoder_stage(128, 128, 64)  #
        self.decoder3 = decoder_stage(128, 128, 64)  #
        self.decoder2 = decoder_stage(128, 128, 64)  #
        self.decoder1 = decoder_stage(128, 128, 64)  #

        #融合尺度增强特征
        self.rfdconv1_enh = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv2_enh = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv3_enh = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv4_enh = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rfdconv5_enh = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)

        #解码尺度增强特征 得到特征2 ->RFM
        self.decoder5_enh = decoder_stage(64, 128, 64)  #
        self.decoder4_enh = decoder_stage(128, 128, 64)  #
        self.decoder3_enh = decoder_stage(128, 128, 64)  #
        self.decoder2_enh = decoder_stage(128, 128, 64)  #
        self.decoder1_enh = decoder_stage(128, 128, 64)  #

        #得到尺度增强特征的输出
        self.out5_enh = out_block(64, sig=True)
        self.out4_enh = out_block(64, sig=True)
        self.out3_enh = out_block(64, sig=True)
        self.out2_enh = out_block(64, sig=True)
        self.out1_enh = out_block(64, sig=True)

        self.rfconv1 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rfconv2 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rfconv3 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rfconv4 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rfconv5 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)

        self.rdconv1 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdconv2 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdconv3 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdconv4 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdconv5 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)

        self.rdfconv1_enh_m = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rdfconv2_enh_m = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rdfconv3_enh_m = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rdfconv4_enh_m = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)
        self.rdfconv5_enh_m = BasicConv2d(192, 64, kernel_size=3, stride=1, padding=1)

        self.rdffuse1 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdffuse2 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdffuse3 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdffuse4 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.rdffuse5 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)

        #解码模态增强特征 得到特征3 ->RFM
        self.decoder5_enh_m = decoder_stage(64, 128, 64)  #
        self.decoder4_enh_m = decoder_stage(128, 128, 64)  #
        self.decoder3_enh_m = decoder_stage(128, 128, 64)  #
        self.decoder2_enh_m = decoder_stage(128, 128, 64)  #
        self.decoder1_enh_m = decoder_stage(128, 128, 64) 

        #得到模态增强特征的输出
        self.out5_enh_m = out_block(64, sig=True)
        self.out4_enh_m = out_block(64, sig=True)
        self.out3_enh_m = out_block(64, sig=True)
        self.out2_enh_m = out_block(64, sig=True)
        self.out1_enh_m = out_block(64, sig=True)

        #解码最终特征 得到预测图
        self.decoder5_final = decoder_stage(64, 128, 64)  #
        self.decoder4_final = decoder_stage(128, 128, 64)  #
        self.decoder3_final = decoder_stage(128, 128, 64)  #
        self.decoder2_final = decoder_stage(128, 128, 64)  #
        self.decoder1_final = decoder_stage(128, 128, 64)  #

        #得到最终输出
        self.out5_final = out_block(64, sig=True)
        self.out4_final = out_block(64, sig=True)
        self.out3_final = out_block(64, sig=True)
        self.out2_final = out_block(64, sig=True)
        #self.out1_final = out_block(64, sig=True)

        #融合rf rd特征
        self.catconv1 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.catconv2 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.catconv3 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.catconv4 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.catconv5 = BasicConv2d(128, 64, kernel_size=3, stride=1, padding=1)

        self.rfm1 = RFMV()
        self.rfm2 = RFMV()
        self.rfm3 = RFMV()
        self.rfm4 = RFMV()
        self.rfm5 = RFMV()

        self.rem1 = REM(64, 64)
        self.rem2 = REM(64, 64)
        self.rem3 = REM(64, 64)
        self.rem4 = REM(64, 64)
        self.rem5 = REM(64, 64)

        self.inplanes = 32
        self.deconv1 = self._make_transpose(TransBasicBlock, 32, 3, stride=2)
        self.inplanes = 16
        self.deconv2 = self._make_transpose(TransBasicBlock, 16, 3, stride=2)
        self.agant1 = self._make_agant_layer(64, 32)
        self.agant2 = self._make_agant_layer(32, 16)
        self.outconv2 = nn.Conv2d(16 * 1, 1, kernel_size=1, stride=1, bias=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, 0.01)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        if spatial_ckpt is not None:
            self.spatial_net.load_state_dict(torch.load(spatial_ckpt, map_location='cpu'))
            print("Successfully load spatial:{}".format(spatial_ckpt))
        if flow_ckpt is not None:
            self.flow_net.load_state_dict(torch.load(flow_ckpt, map_location='cpu'))
            print("Successfully load flow:{}".format(flow_ckpt))
        if depth_ckpt is not None:
            self.depth_net.load_state_dict(torch.load(depth_ckpt, map_location='cpu'))
            print("Successfully load depth:{}".format(depth_ckpt))

    def load_pretrain_model(self, model_path):
        pretrain_dict = torch.load(model_path)
        model_dict = {}
        state_dict = self.state_dict()
        for k, v in pretrain_dict.items():
            if k in state_dict:
                model_dict[k] = v
        state_dict.update(model_dict)
        self.load_state_dict(state_dict)

    def forward(self, image, flow, depth):

        #生成多层特征
        rgb_out4, rgb_out1, img_conv1_feat, rgb_out2, rgb_out3, rgb_out5_aspp, course_img = self.spatial_net.rgb_bkbone(image)

        flow_out4, flow_out1, flow_conv1_feat, flow_out2, flow_out3, flow_out5_aspp, course_flo = self.flow_net.flow_bkbone(flow)

        depth_out4, depth_out1, depth_conv1_feat, depth_out2, depth_out3, depth_out5_aspp, course_dep = self.depth_net.depth_bkbone(depth)

        flow_out1_squ, flow_out2_squ, flow_out3_squ, flow_out4_squ, flow_out5_squ = self.flow_net.squeeze1_flow(
            flow_out1), \
            self.flow_net.squeeze2_flow(flow_out2), \
            self.flow_net.squeeze3_flow(flow_out3), \
            self.flow_net.squeeze4_flow(flow_out4), \
            self.flow_net.squeeze5_flow(flow_out5_aspp)

        depth_out1_squ, depth_out2_squ, depth_out3_squ, depth_out4_squ, depth_out5_squ = self.depth_net.squeeze1_depth(
            depth_out1), \
            self.depth_net.squeeze2_depth(depth_out2), \
            self.depth_net.squeeze3_depth(depth_out3), \
            self.depth_net.squeeze4_depth(depth_out4), \
            self.depth_net.squeeze5_depth(depth_out5_aspp)

        rgb_out1_squ, rgb_out2_squ, rgb_out3_squ, rgb_out4_squ, rgb_out5_squ = self.spatial_net.squeeze1(
            rgb_out1), \
            self.spatial_net.squeeze2(rgb_out2), \
            self.spatial_net.squeeze3(rgb_out3), \
            self.spatial_net.squeeze4(rgb_out4), \
            self.spatial_net.squeeze5(rgb_out5_aspp)
        
        rfd1 = self.rfdconv1(torch.cat((flow_out1_squ, depth_out1_squ, rgb_out1_squ), dim=1))
        rfd2 = self.rfdconv2(torch.cat((flow_out2_squ, depth_out2_squ, rgb_out2_squ), dim=1))
        rfd3 = self.rfdconv3(torch.cat((flow_out3_squ, depth_out3_squ, rgb_out3_squ), dim=1))
        rfd4 = self.rfdconv4(torch.cat((flow_out4_squ, depth_out4_squ, rgb_out4_squ), dim=1))
        rfd5 = self.rfdconv5(torch.cat((flow_out5_squ, depth_out5_squ, rgb_out5_squ), dim=1))

        rfd_feature5 = self.decoder5(rfd5)

        rfd_feature4 = self.decoder4(torch.cat([rfd_feature5, rfd4], 1))
        B, C, H, W = rfd3.size()
        rfd_feature3 = self.decoder3(
            torch.cat((F.interpolate(rfd_feature4, (H, W), mode='bilinear', align_corners=True), rfd3), 1))
        B, C, H, W = rfd2.size()
        rfd_feature2 = self.decoder2(
            torch.cat((F.interpolate(rfd_feature3, (H, W), mode='bilinear', align_corners=True), rfd2), 1))
        B, C, H, W = rfd1.size()
        rfd_feature1 = self.decoder1(
            torch.cat((F.interpolate(rfd_feature2, (H, W), mode='bilinear', align_corners=True), rfd1), 1))
        

        weight_rgb = self.psf_rgb([rgb_out1_squ, rgb_out2_squ, rgb_out3_squ, rgb_out4_squ, rgb_out5_squ])
        weight_flo = self.psf_flo([flow_out1_squ, flow_out2_squ, flow_out3_squ, flow_out4_squ, flow_out5_squ])
        weight_dep = self.psf_dep([depth_out1_squ, depth_out2_squ, depth_out3_squ, depth_out4_squ, depth_out5_squ])
 
        weight_rgb = nn.AdaptiveAvgPool2d(1)(weight_rgb)
        weight_flo = nn.AdaptiveAvgPool2d(1)(weight_flo)
        weight_dep = nn.AdaptiveAvgPool2d(1)(weight_dep)

        #自我增强
        rgb_out1_squ, rgb_out2_squ, rgb_out3_squ, rgb_out4_squ, rgb_out5_squ = weight_rgb[:,0:1] * rgb_out1_squ,weight_rgb[:,1:2] * rgb_out2_squ,weight_rgb[:,2:3] * rgb_out3_squ,weight_rgb[:,3:4] * rgb_out4_squ,weight_rgb[:,4:5] * rgb_out5_squ
        flo_out1_squ, flo_out2_squ, flo_out3_squ, flo_out4_squ, flo_out5_squ = weight_flo[:,0:1] * flow_out1_squ,weight_flo[:,1:2] * flow_out2_squ,weight_flo[:,2:3] * flow_out3_squ,weight_flo[:,3:4] * flow_out4_squ,weight_flo[:,4:5] * flow_out5_squ
        dep_out1_squ, dep_out2_squ, dep_out3_squ, dep_out4_squ, dep_out5_squ = weight_dep[:,0:1] * depth_out1_squ,weight_dep[:,1:2] * depth_out2_squ,weight_dep[:,2:3] * depth_out3_squ,weight_dep[:,3:4] * depth_out4_squ,weight_dep[:,4:5] * depth_out5_squ

        rfd1_enh = self.rfdconv1_enh(torch.cat((flo_out1_squ, dep_out1_squ, rgb_out1_squ), dim=1))
        rfd2_enh = self.rfdconv2_enh(torch.cat((flo_out2_squ, dep_out2_squ, rgb_out2_squ), dim=1))
        rfd3_enh = self.rfdconv3_enh(torch.cat((flo_out3_squ, dep_out3_squ, rgb_out3_squ), dim=1))
        rfd4_enh = self.rfdconv4_enh(torch.cat((flo_out4_squ, dep_out4_squ, rgb_out4_squ), dim=1))
        rfd5_enh = self.rfdconv5_enh(torch.cat((flo_out5_squ, dep_out5_squ, rgb_out5_squ), dim=1))

        rfd_feature5_enh = self.decoder5_enh(rfd5_enh)

        rfd_feature4_enh = self.decoder4_enh(torch.cat([rfd_feature5_enh, rfd4_enh], 1))
        B, C, H, W = rfd3.size()
        rfd_feature3_enh = self.decoder3_enh(
            torch.cat((F.interpolate(rfd_feature4_enh, (H, W), mode='bilinear', align_corners=True), rfd3_enh), 1))
        B, C, H, W = rfd2.size()
        rfd_feature2_enh = self.decoder2_enh(
            torch.cat((F.interpolate(rfd_feature3_enh, (H, W), mode='bilinear', align_corners=True), rfd2_enh), 1))
        B, C, H, W = rfd1.size()
        rfd_feature1_enh = self.decoder1_enh(
            torch.cat((F.interpolate(rfd_feature2_enh, (H, W), mode='bilinear', align_corners=True), rfd1_enh), 1))
        
        rfd_out1_enh = self.out1_enh(rfd_feature1_enh, H * 4, W * 4)
        rfd_out2_enh = self.out2_enh(rfd_feature2_enh, H * 4, W * 4)
        rfd_out3_enh = self.out3_enh(rfd_feature3_enh, H * 4, W * 4)
        rfd_out4_enh = self.out4_enh(rfd_feature4_enh, H * 4, W * 4)
        rfd_out5_enh = self.out5_enh(rfd_feature5_enh, H * 4, W * 4)

        rd1 = self.rdconv1(torch.cat((rgb_out1_squ, dep_out1_squ), dim=1))
        rd2 = self.rdconv2(torch.cat((rgb_out2_squ, dep_out2_squ), dim=1))
        rd3 = self.rdconv3(torch.cat((rgb_out3_squ, dep_out3_squ), dim=1))
        rd4 = self.rdconv4(torch.cat((rgb_out4_squ, dep_out4_squ), dim=1))
        rd5 = self.rdconv5(torch.cat((rgb_out5_squ, dep_out5_squ), dim=1))

        rf1 = self.rfconv1(torch.cat((rgb_out1_squ, flo_out1_squ), dim=1))
        rf2 = self.rfconv2(torch.cat((rgb_out2_squ, flo_out2_squ), dim=1))
        rf3 = self.rfconv3(torch.cat((rgb_out3_squ, flo_out3_squ), dim=1))
        rf4 = self.rfconv4(torch.cat((rgb_out4_squ, flo_out4_squ), dim=1))
        rf5 = self.rfconv5(torch.cat((rgb_out5_squ, flo_out5_squ), dim=1))

        w_rd = self.psf_rd([rd1, rd2, rd3, rd4, rd5])
        w_rf = self.psf_rf([rf1, rf2, rf3, rf4, rf5])

        B, C, H, W = flow_out1.size()
        w_rd1 = F.interpolate(w_rd, (H, W), mode='bilinear', align_corners=True)
        w_rf1 = F.interpolate(w_rf, (H, W), mode='bilinear', align_corners=True)

        B, C, H, W = flow_out2.size()
        w_rd2 = F.interpolate(w_rd, (H, W), mode='bilinear', align_corners=True)
        w_rf2 = F.interpolate(w_rf, (H, W), mode='bilinear', align_corners=True)

        B, C, H, W = flow_out3.size()
        w_rd3 = F.interpolate(w_rd, (H, W), mode='bilinear', align_corners=True)
        w_rf3 = F.interpolate(w_rf, (H, W), mode='bilinear', align_corners=True)

        B, C, H, W = flow_out4.size()
        w_rd4 = F.interpolate(w_rd, (H, W), mode='bilinear', align_corners=True)
        w_rf4 = F.interpolate(w_rf, (H, W), mode='bilinear', align_corners=True)

        B, C, H, W = flow_out5_aspp.size()
        w_rd5 = F.interpolate(w_rd, (H, W), mode='bilinear', align_corners=True)
        w_rf5 = F.interpolate(w_rf, (H, W), mode='bilinear', align_corners=True)

        r1 = self.rdffuse1(torch.cat([rgb_out1_squ*w_rd1[:,0:1], rgb_out1_squ*w_rd1[:,0:1]],1))
        r2 = self.rdffuse2(torch.cat([rgb_out2_squ*w_rd2[:,0:1], rgb_out2_squ*w_rd2[:,0:1]],1))
        r3 = self.rdffuse3(torch.cat([rgb_out3_squ*w_rd3[:,0:1], rgb_out3_squ*w_rd3[:,0:1]],1))
        r4 = self.rdffuse4(torch.cat([rgb_out4_squ*w_rd4[:,0:1], rgb_out4_squ*w_rd4[:,0:1]],1))
        r5 = self.rdffuse5(torch.cat([rgb_out5_squ*w_rd5[:,0:1], rgb_out5_squ*w_rd5[:,0:1]],1))

        f1 = flo_out1_squ * w_rf1[:,1:2]
        f2 = flo_out2_squ * w_rf2[:,1:2]
        f3 = flo_out3_squ * w_rf3[:,1:2]
        f4 = flo_out4_squ * w_rf4[:,1:2]
        f5 = flo_out5_squ * w_rf5[:,1:2]

        d1 = dep_out1_squ * w_rd1[:,1:2]
        d2 = dep_out2_squ * w_rd2[:,1:2]
        d3 = dep_out3_squ * w_rd3[:,1:2]
        d4 = dep_out4_squ * w_rd4[:,1:2]
        d5 = dep_out5_squ * w_rd5[:,1:2]

        m1 = self.rdfconv1_enh_m(torch.cat((f1, d1, r1), dim=1))
        m2 = self.rdfconv2_enh_m(torch.cat((f2, d2, r2), dim=1))
        m3 = self.rdfconv3_enh_m(torch.cat((f3, d3, r3), dim=1))
        m4 = self.rdfconv4_enh_m(torch.cat((f4, d4, r4), dim=1))
        m5 = self.rdfconv5_enh_m(torch.cat((f5, d5, r5), dim=1))


        rfd_feature5_enh_m = self.decoder5_enh_m(m5)
        rfd_feature4_enh_m = self.decoder4_enh_m(torch.cat([rfd_feature5_enh_m, m4], 1))
        B, C, H, W = rfd_feature3_enh.size()
        rfd_feature3_enh_m = self.decoder3_enh_m(
            torch.cat((F.interpolate(rfd_feature4_enh_m, (H, W), mode='bilinear', align_corners=True), m3), 1))
        B, C, H, W = rfd_feature2_enh.size()
        rfd_feature2_enh_m = self.decoder2_enh_m(
            torch.cat((F.interpolate(rfd_feature3_enh_m, (H, W), mode='bilinear', align_corners=True), m2), 1))
        B, C, H, W = rfd_feature1_enh.size()
        rfd_feature1_enh_m = self.decoder1_enh_m(
            torch.cat((F.interpolate(rfd_feature2_enh_m, (H, W), mode='bilinear', align_corners=True), m1), 1))
        
        rfd_enh5_m = self.out5_enh_m(rfd_feature5_enh_m, H * 4, W * 4)
        rfd_enh4_m = self.out4_enh_m(rfd_feature4_enh_m, H * 4, W * 4)
        rfd_enh3_m = self.out3_enh_m(rfd_feature3_enh_m, H * 4, W * 4)
        rfd_enh2_m = self.out2_enh_m(rfd_feature2_enh_m, H * 4, W * 4)
        rfd_enh1_m = self.out1_enh_m(rfd_feature1_enh_m, H * 4, W * 4)

        fusion1 = self.rfm1(m1, rfd_feature1, rfd_feature1_enh)
        fusion2 = self.rfm2(m2, rfd_feature2, rfd_feature2_enh)
        fusion3 = self.rfm3(m3, rfd_feature3, rfd_feature3_enh)
        fusion4 = self.rfm4(m4, rfd_feature4, rfd_feature4_enh)
        fusion5 = self.rfm5(m5, rfd_feature5, rfd_feature5_enh)

        feature5 = self.decoder5_final(fusion5)
        feature5 = self.rem5(feature5)

        feature4 = self.decoder4_final(torch.cat([feature5, fusion4], 1))
        feature4 = self.rem4(feature4)

        B, C, H, W = fusion3.size()
        feature3 = self.decoder3_final(
            torch.cat((F.interpolate(feature4, (H, W), mode='bilinear', align_corners=True), fusion3), 1))
        feature3 = self.rem3(feature3)

        B, C, H, W = fusion2.size()
        feature2 = self.decoder2_final(
            torch.cat((F.interpolate(feature3, (H, W), mode='bilinear', align_corners=True), fusion2), 1))
        feature2 = self.rem2(feature2)

        B, C, H, W = fusion1.size()
        feature1 = self.decoder1_final(
            torch.cat((F.interpolate(feature2, (H, W), mode='bilinear', align_corners=True), fusion1), 1))
        feature1 = self.rem1(feature1)

        decoder_out5 = self.out5_final(feature5, H * 4, W * 4)
        decoder_out4 = self.out4_final(feature4, H * 4, W * 4)
        decoder_out3 = self.out3_final(feature3, H * 4, W * 4)
        decoder_out2 = self.out2_final(feature2, H * 4, W * 4)

        y = self.agant1(feature1)
        y = self.deconv1(y)
        y = self.agant2(y)
        y = self.deconv2(y)
        decoder_out1 = self.outconv2(y)

        return [decoder_out1,decoder_out2,decoder_out3,decoder_out4,decoder_out5], [rfd_out1_enh, rfd_out2_enh, rfd_out3_enh, rfd_out4_enh, rfd_out5_enh], [rfd_enh1_m, rfd_enh2_m, rfd_enh3_m, rfd_enh4_m, rfd_enh5_m]

    def _make_agant_layer(self, inplanes, planes):
        layers = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1,
                      stride=1, padding=0, bias=False),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )
        return layers

    def _make_transpose(self, block, planes, blocks, stride=1):
        upsample = None
        if stride != 1:
            upsample = nn.Sequential(
                nn.ConvTranspose2d(self.inplanes, planes,
                                   kernel_size=2, stride=stride,
                                   padding=0, bias=False),
                nn.BatchNorm2d(planes),
            )
        elif self.inplanes != planes:
            upsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

        layers = []

        for i in range(1, blocks):
            layers.append(block(self.inplanes, self.inplanes))

        layers.append(block(self.inplanes, planes, stride, upsample))
        self.inplanes = planes

        return nn.Sequential(*layers)

if __name__ == '__main__':
    model = Model(3, 'train')
    image = flow = depth = torch.ones([2, 3, 224, 224])
    decoder_out = model(image, flow, depth)
    print(model)