# Python file to load models 
from monai.networks.nets.attentionunet import *
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.networks.nets.segresnet import *
from monai.networks.nets.swin_unetr import *


import torch
import torch.nn as nn

def get_swinunetr_model(in_channels=1, out_channels=1):
    """
        Create and return a simple 2D SwinUNETR model using MONAI.
    
        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels: 1 for binary (tumour / no tumour)
                segmentation with a sigmoid, or more for multi-class segmentation.
        
        Returns:
            monai.networks.nets.SwinUNETR: The SegResNet model.
        """
    model = SwinUNETR(
        spatial_dims=2,
        in_channels=in_channels, 
        out_channels=out_channels,
        feature_size=48,
        )
    
    return model




def get_segres_model(in_channels=1, out_channels=1):
    """
    Create and return a simple 2D SegResNet model using MONAI.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels: 1 for binary (tumour / no tumour)
            segmentation with a sigmoid, or more for multi-class segmentation.
    
    Returns:
        monai.networks.nets.SegResNet: The SegResNet model.
    """
    model = SegResNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        #channels=(32, 64, 128, 256),
        #strides=(2, 2, 2),
        #num_res_units=2,
        norm=Norm.BATCH,
    )
    
    return model


def get_unet_model(in_channels=1, out_channels=1):
    """
    Create and return a simple 2D UNET model using MONAI.

    Args:
        in_channels (int): Number of input channels. Default is 4, one for each MRI sequence
            (FLAIR, T1w, T1gd, T2w).
        out_channels (int): Number of output channels: 1 for binary (tumour / no tumour)
            segmentation with a sigmoid, or more for multi-class segmentation.
    
    Returns:
        monai.networks.nets.UNet: The UNET model.
    """
    model = UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        # channels=(32, 64, 128, 256),
        # channels=(64, 128, 256, 512),
        channels=(32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm=Norm.BATCH,
    )
    
    return model



def get_deeplabv3_model(in_channels=1, out_channels=1, pretrained=True):

    # https://pytorch.org/hub/pytorch_vision_deeplabv3_resnet101/
    model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_resnet50', pretrained=pretrained)
    # or any of these variants
    # model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_resnet101', pretrained=True)
    # model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_mobilenet_v3_large', pretrained=True)

    # since the default is for 3 channels RGB imgs, we have to change the conv layer to accept 1 channel of ultrsound img 
    if in_channels != 3:
        old_conv = model.backbone.conv1
        new_conv = nn.Conv2d(in_channels, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=False)
        model.backbone.conv1 = new_conv
        if pretrained:
            new_conv.weight.data=old_conv.weight.data.mean(dim=1, keepdim=True) # to average weights across channels

    model.classifier[4] =nn.Conv2d(256, out_channels, kernel_size=1) # change the classifier to output 1 channel for binary segmentation
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, out_channels, kernel_size=1)

    return model