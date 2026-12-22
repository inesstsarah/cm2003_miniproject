# Python file to load models 
from monai.networks.nets.attentionunet import *
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.networks.nets.segresnet import *


def get_segres_model(in_channels=4, out_channels=1):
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


def get_unet_model(in_channels=4, out_channels=1):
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
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2),
        num_res_units=2,
        norm=Norm.BATCH,
    )
    
    return model
