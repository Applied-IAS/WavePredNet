import convlstm

import torch
import torch.nn as nn
from torch.nn import functional as F

import copy

import torch
from torch import nn
from modules import ConvSC, Inception
from pytorch_wavelets import DWTForward, DWTInverse

import math

import wavelet
from functools import partial

def stride_generator(N, reverse=False):
    strides = [1, 2]*10
    if reverse: return list(reversed(strides[:N]))
    else: return strides[:N]

class Encoder(nn.Module):
    def __init__(self,C_in, C_hid, N_S):
        super(Encoder,self).__init__()
        strides = stride_generator(N_S)
        self.enc = nn.Sequential(
            ConvSC(C_in, C_hid, stride=strides[0]),
            *[ConvSC(C_hid, C_hid, stride=s) for s in strides[1:]]
        )
    
    def forward(self,x):
        enc1 = self.enc[0](x)
        latent = enc1
        for i in range(1,len(self.enc)):
            latent = self.enc[i](latent)
        return latent,enc1


class Decoder(nn.Module):
    def __init__(self,C_hid, C_out, N_S):
        super(Decoder,self).__init__()
        strides = stride_generator(N_S, reverse=True)
        self.dec = nn.Sequential(
            *[ConvSC(C_hid, C_hid, stride=s, transpose=True) for s in strides[:-1]],
            ConvSC(2*C_hid, C_hid, stride=strides[-1], transpose=True)
        )
        self.readout = nn.Conv2d(C_hid, C_out, 1)
    
    def forward(self, hid, enc1=None):
        for i in range(0,len(self.dec)-1):
            hid = self.dec[i](hid)
        Y = self.dec[-1](torch.cat([hid, enc1], dim=1))
        Y = self.readout(Y)
        return Y

class Mid_Xnet(nn.Module):
    def __init__(self, channel_in, channel_hid, N_T, incep_ker = [3,5,7,11], groups=8):
        super(Mid_Xnet, self).__init__()

        self.N_T = N_T
        enc_layers = [Inception(channel_in, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups)]
        for i in range(1, N_T-1):
            enc_layers.append(Inception(channel_hid, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups))
        enc_layers.append(Inception(channel_hid, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups))

        dec_layers = [Inception(channel_hid, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups)]
        for i in range(1, N_T-1):
            dec_layers.append(Inception(2*channel_hid, channel_hid//2, channel_hid, incep_ker= incep_ker, groups=groups))
        dec_layers.append(Inception(2*channel_hid, channel_hid//2, channel_in, incep_ker= incep_ker, groups=groups))

        self.enc = nn.Sequential(*enc_layers)
        self.dec = nn.Sequential(*dec_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T*C, H, W)

        skips = []
        z = x
        for i in range(self.N_T):
            z = self.enc[i](z)
            if i < self.N_T - 1:
                skips.append(z)

        z = self.dec[0](z)
        for i in range(1, self.N_T):
            z = self.dec[i](torch.cat([z, skips[-i]], dim=1))

        y = z.reshape(B, T, C, H, W)
        return y

class WaveConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, multi_level=0, stride=1):
        super(WaveConv, self).__init__()
        self.conv_branch = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, groups = in_channels, stride = stride, padding=1, bias=True)
        self.wave_branchs = nn.ModuleList(
           [ Wave2D() for i in range(multi_level)]
        )

        self.dw_convs = nn.ModuleList(
           [ nn.Conv2d(4*in_channels, 4*out_channels, kernel_size=kernel_size, groups = 4*in_channels, stride = stride, padding=1, bias=True) for i in range(multi_level)]
        )

        self.up_convs = nn.ModuleList(
           [ 
                nn.ConvTranspose2d(
                in_channels=4*in_channels,     
                out_channels=in_channels,    
                kernel_size=4,     
                stride=2,          
                padding=1,         
                output_padding=0   
            )
            for i in range(multi_level)
        ]
        )
        self.multi_level = multi_level

    def forward(self, x):
        base_conv_feature = self.conv_branch(x)
        if self.multi_level == 0:
            return base_conv_feature
        else:
            low_features = []
            high_features = []
            previous_wavelet_feature = self.wave_branchs[0](x)

            low_features.append(previous_wavelet_feature[:,:,0:1])
            high_features.append(previous_wavelet_feature[:,:,1:4])
            
            for i in range(1, self.multi_level):
                previous_wavelet_feature_low = previous_wavelet_feature[:,:,0]
                current_wavelet_feature = self.wave_branchs[i](previous_wavelet_feature_low)

                low_features.append(current_wavelet_feature[:,:,0:1])
                high_features.append(current_wavelet_feature[:,:,1:4])

                previous_wavelet_feature = current_wavelet_feature

            init_wave_features = torch.cat((low_features[self.multi_level-1], high_features[self.multi_level-1]), 2)
            b, c, _, h, w = init_wave_features.shape
            previous_temp = self.dw_convs[self.multi_level-1](init_wave_features.reshape(b, 4*c, h, w))

            for i in range(self.multi_level-2, -1, -1):
                previous_layer_low = self.up_convs[i+1](previous_temp).unsqueeze(2) 
                merged_wave_features = torch.cat((previous_layer_low + low_features[i], high_features[i]), 2)
                b, c, _, h, w = merged_wave_features.shape
                current_temp = self.dw_convs[i](merged_wave_features.reshape(b, 4*c, h, w))
                previous_temp = current_temp
            return base_conv_feature + self.up_convs[0](previous_temp)

class Low_High_Freq_Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation=3):
        super(Low_High_Freq_Model, self).__init__()
        self.channels = in_channels
        self.low_conv = nn.Sequential(nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,  
            kernel_size=kernel_size,
            groups=in_channels,  
            dilation=dilation,
            padding=dilation * (kernel_size // 2), 
            bias=True
        ),
        nn.ReLU()
        )
        self.high_conv = nn.Conv2d(3*in_channels, 3*out_channels, kernel_size=kernel_size, groups = 3*in_channels, stride = stride, padding=1, bias=True)

    def forward(self, x):
        low_freq = x[:,:self.channels,:,:]
        high_freq = x[:,self.channels:,:,:]
        return torch.cat((self.low_conv(low_freq), self.high_conv(high_freq)), 1)

        

class New_WaveConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, multi_level=0, stride=1):
        super(New_WaveConv, self).__init__()
        self.conv_branch = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, groups = in_channels, stride = stride, padding=1, bias=True)
        self.wave_branchs = nn.ModuleList(
           [ Wave2D() for i in range(multi_level)]
        )

        self.dw_convs = nn.ModuleList(
           [ Low_High_Freq_Model(in_channels, out_channels, kernel_size, stride) for i in range(multi_level)]
        )

        self.up_convs = nn.ModuleList(
           [  
            Inverse_Wave2D() 
            for i in range(multi_level)
        ]
        )
        self.multi_level = multi_level

    def forward(self, x):
        base_conv_feature = self.conv_branch(x)
        if self.multi_level == 0:
            return base_conv_feature
        else:
            low_features = []
            high_features = []
            previous_wavelet_feature = self.wave_branchs[0](x)

            low_features.append(previous_wavelet_feature[:,:,0:1])
            high_features.append(previous_wavelet_feature[:,:,1:4])
            
            for i in range(1, self.multi_level):
                previous_wavelet_feature_low = previous_wavelet_feature[:,:,0]
                current_wavelet_feature = self.wave_branchs[i](previous_wavelet_feature_low)

                low_features.append(current_wavelet_feature[:,:,0:1])
                high_features.append(current_wavelet_feature[:,:,1:4])

                previous_wavelet_feature = current_wavelet_feature

            init_wave_features = torch.cat((low_features[self.multi_level-1], high_features[self.multi_level-1]), 2)
            b, c, _, h, w = init_wave_features.shape
            previous_temp = self.dw_convs[self.multi_level-1](init_wave_features.reshape(b, 4*c, h, w))

            for i in range(self.multi_level-2, -1, -1):
                previous_layer_low = self.up_convs[i+1](previous_temp) 
                previous_layer_low = previous_layer_low.unsqueeze(2)
                merged_wave_features = torch.cat((previous_layer_low + low_features[i], high_features[i]), 2)
                b, c, _, h, w = merged_wave_features.shape
                current_temp = self.dw_convs[i](merged_wave_features.reshape(b, 4*c, h, w))
                previous_temp = current_temp
            return base_conv_feature + self.up_convs[0](previous_temp)

class TempCasConv(nn.Module):

    def __init__(self, multi_level, inplanes, planes, stride=1, downsample=None, attention = 1, reduction = 16, kernel=3, baseWidth=32, scale = 8, expansion = 8, stype='normal'):
        super(TempCasConv, self).__init__()

        self.expansion = expansion

        width = int(math.floor(planes * (baseWidth/64.0)))
        self.conv1 = nn.Conv2d(inplanes, width*scale, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width*scale)
        
        if scale == 1:
          self.nums = 1
        else:
          self.nums = scale
        if stype == 'stage':
            self.pool = nn.AvgPool2d(kernel_size=3, stride = stride, padding=1)
        convs = []
        bns = []
        for i in range(self.nums):
          convs.append(New_WaveConv(width, width, kernel_size=kernel, multi_level=multi_level))
          bns.append(nn.BatchNorm2d(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.conv3 = nn.Conv2d(width*scale, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stype = stype
        self.scale = scale
        self.width  = width

        self.attention = attention

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
          if i==0 or self.stype=='stage':
            sp = spx[i]
          else:
            sp = sp + spx[i]
          sp = self.convs[i](sp)
          sp = self.relu(self.bns[i](sp))
          if i==0:
            out = sp
          else:
            out = torch.cat((out, sp), 1) 
        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)

        return out

class TempCasConv_dilated(nn.Module):

    def __init__(self, inplanes, planes, stride=1, downsample=None, attention = 1, reduction = 16, kernel=3, baseWidth=32, scale = 8, expansion = 8, stype='normal', dilation=3):
        super(TempCasConv_dilated, self).__init__()

        self.expansion = expansion

        width = int(math.floor(planes * (baseWidth/64.0)))
        self.conv1 = nn.Conv2d(inplanes, width*scale, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width*scale)
        
        if scale == 1:
          self.nums = 1
        else:
          self.nums = scale
        if stype == 'stage':
            self.pool = nn.AvgPool2d(kernel_size=3, stride = stride, padding=1)
        convs = []
        bns = []
        for i in range(self.nums):
          convs.append(nn.Conv2d(
            in_channels=width,
            out_channels=width,  
            kernel_size=kernel,
            groups=width,  
            dilation=dilation,
            padding=dilation * (kernel // 2),  
            bias=True
        ))
          bns.append(nn.BatchNorm2d(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.conv3 = nn.Conv2d(width*scale, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stype = stype
        self.scale = scale
        self.width  = width

        self.attention = attention

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
          if i==0 or self.stype=='stage':
            sp = spx[i]
          else:
            sp = sp + spx[i]
          sp = self.convs[i](sp)
          sp = self.relu(self.bns[i](sp))
          if i==0:
            out = sp
          else:
            out = torch.cat((out, sp), 1) 
        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)

        return out

class Wave2D(nn.Module):
    def __init__(self, ):
        super(Wave2D, self).__init__()
        self.wt = DWTForward(J=1, mode='zero', wave='haar')
        
    def forward(self, x):
        yL, yH = self.wt(x)
        y_HL = yH[0][:,:,0,::]
        y_LH = yH[0][:,:,1,::]
        y_HH = yH[0][:,:,2,::]

        yL = yL.unsqueeze(2)
        x = torch.cat([yL, yH[0]], dim=2)
        return x

class Inverse_Wave2D(nn.Module):
    def __init__(self, ):
        super(Inverse_Wave2D, self).__init__()
        self.iwt = DWTInverse(wave='haar')
        
    def forward(self, feature_maps):
        b,C,h,w = feature_maps.shape
        c = C // 4
        yl, yh = feature_maps[:,:c,:,:], feature_maps[:,c:,:,:]
        yh = yh.reshape(b, c, 3, h, w)
        yh = [yh]
        x = self.iwt((yl, yh))
        return x

class WaveBlock(nn.Module):
    def __init__(self, multi_level, in_channels, out_channels, kernel, baseWidth, scale, expansion, attention, wt_type='db1', reduction=16):
        super(WaveBlock, self).__init__()
        self.wt_filter, self.iwt_filter = wavelet.create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.temporal_modeling = TempCasConv(multi_level, in_channels, out_channels, kernel = kernel, baseWidth = baseWidth, scale = scale, expansion = expansion, attention = attention)

        self.pooling = nn.AdaptiveAvgPool2d([1, 1])
        self.attention = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid())

        self.wavelet_layer = Wave2D()
        self.up_com =  torch.nn.PixelShuffle(upscale_factor=2)
        self.fusion_layer = nn.Conv2d(2*in_channels, in_channels, kernel_size=1, bias=False)

    def forward(self, input):
        i_temp = self.temporal_modeling(input)
        # the low-freq and high-freq branch
        # print('this is the input', input)
        # mid = self.wave_encoder(input)
        # mid = wavelet.wavelet_transform(input, self.wt_filter)
        mid = self.wavelet_layer(input)
        low_freq_compents = mid[:,:,0,:,:]
        # high_freq_compents = mid[:,:,1:,:,:]
        high_freq_compents1 = mid[:,:,1,:,:]
        high_freq_compents2 = mid[:,:,2,:,:]
        high_freq_compents3 = mid[:,:,3,:,:]

        b, c,  h, w = low_freq_compents.shape
        low_freq_compents = low_freq_compents.reshape(b, c, h, w)
        # high_freq_compents = high_freq_compents.reshape(b, c*3, h, w)
        high_freq_compents1 = high_freq_compents1.reshape(b, c, h, w)
        high_freq_compents2 = high_freq_compents2.reshape(b, c, h, w)
        high_freq_compents3 = high_freq_compents3.reshape(b, c, h, w)

        low_temp = self.low_freq_temporal_modeling(low_freq_compents)
        # high_temp = self.high_freq_temporal_modeling(high_freq_compents)
        high_temp1 = self.high_freq_temporal_modeling1(high_freq_compents1)
        high_temp2 = self.high_freq_temporal_modeling2(high_freq_compents2)
        high_temp3 = self.high_freq_temporal_modeling3(high_freq_compents3)
        
        # merge_temp = torch.cat((low_temp, high_temp), 1)
        merge_temp = torch.cat((low_temp, high_temp1, high_temp2, high_temp3), 1)

        merge_temp = self.up_com(merge_temp)
        B, C, _, _ = merge_temp.shape
        # need an attention layer to refine the wave features.
        y = self.pooling(merge_temp).view(B, C)
        y = self.attention(y).view(B, C, 1, 1)
        fuse_feature = i_temp * y.expand_as(merge_temp)
        # merge_temp = merge_temp.reshape(b, c, 4, h, w)
        # final_temp = self.wave_decoder(merge_temp)
        # final_temp = wavelet.inverse_wavelet_transform(merge_temp, self.iwt_filter)
        # refinement

        # refine_final_temp = self.attention(final_temp)
        # refine_final_temp = torch.mul(i_temp, refine_final_temp)
        # final_temp = self.merge_layer(merge_temp)
        # final_temp = self.up_com(merge_temp)

        # fuse_feature = self.fusion_layer(torch.cat((i_temp, final_temp), 1))
        # fuse_feature = self.fusion_layer(i_temp + refine_final_temp)
        # fuse_feature = self.fusion_layer(i_temp)
        # fuse_feature = self.fusion_layer(torch.cat((torch.zeros_like(i_temp), final_temp), 1))
        # fuse_feature = self.fusion_layer(torch.cat((torch.zeros_like(final_temp), i_temp), 1))
        
        # return i_temp + final_temp # combination of the three branches.1
        return fuse_feature
        # return i_temp

class WavePredNet(nn.Module):
    def __init__(self, shape_in=[8, 1, 256, 256], multi_level=2, in_channels=512, out_channels=64, kernel = 3, attention = 1, baseWidth = 32, scale=8, expansion=8, blocks=4, hid_S=16, hid_T=256, N_S=4, N_T=8, incep_ker=[3,5,7,11], groups=8):
        super(WavePredNet, self).__init__()
        T, C, H, W = shape_in
        self.enc = Encoder(C, hid_S, N_S)
        hids = []
        for i in range(blocks):
            hids.append(WaveBlock(multi_level, in_channels, out_channels, kernel = kernel, baseWidth = baseWidth, scale = scale, expansion = expansion, attention = attention))
        self.hid = nn.Sequential(*hids)
        
        self.dec = Decoder(hid_S, C, N_S)


    def forward(self, x_raw): 
        B, T, C, H, W = x_raw.shape
        x = x_raw.contiguous().view(B*T, C, H, W)

        embed, skip = self.enc(x)
        _, C_, H_, W_ = embed.shape
        z = embed.contiguous().view(B, T*C_, H_, W_)
        
        hid = self.hid(z)
        
        hid = hid.reshape(B*T, C_, H_, W_)


        Y = self.dec(hid, skip)
        Y = Y.reshape(B, T, C, H, W)
        return Y



class Predictor(nn.Module):
    def __init__(self, args):
        super(Predictor, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_length = args.out_len
        self.input_length = args.short_len
        self.model = WavePredNet(multi_level=args.multi_level, in_channels = args.in_channels, out_channels = args.out_channels, kernel = args.kernel, baseWidth = args.baseWidth, scale = args.scale, expansion = args.expansion, attention = args.attention, blocks = args.blocks,  hid_S = args.hid_S, hid_T = args.hid_T, N_S = args.N_S, N_T = args.N_T, groups = args.groups)

    def forward(self, batch_x):
        cnt = self.output_length // self.input_length
        pred_y = []
        temp = batch_x
        if cnt == 0 and self.output_length > 0:
            cnt = 1
        for i in range(cnt):
            temp = self.model(temp)
            pred_y.append(temp)
        pred_y = torch.cat(pred_y, 1)[:,:self.output_length]
        return pred_y