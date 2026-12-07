"""The ResNet-50 of the two unified plugins resnet50_vito_8deg_cc and resnet50_moclr8deg, one copy for both: the one of
the brainscore_vision plugins resnet50-VITO-8deg-cc (helpers/resnet.py, helpers/spatialattn.py)
and resnet50-moclr8deg (helpers/helpers.py): a torchvision ResNet with timm's Conv2dSame convolutions and, for
VITO, an attention pooling in place of the average pooling. The classes are copied unchanged; left out are the
parts these two models do not use (the torchvision weight tables, BasicBlock, the blur pooling, the
zero_init_residual option, a usage log call). The forward pass is that of the VITO file; the MoCLR file computes
one more pooling only with attention pooling, which MoCLR does not use, so the outputs are the same."""
from typing import Callable, List, Optional

import torch.nn as nn
from timm.layers import Conv2dSame
from torch import Tensor


class DSConv2d(nn.Module):
	def __init__(self, nin, kernels_per_layer, nout): 
		super(DSConv2d, self).__init__() 
		self.depthwise = nn.Conv2d(nin, nin * kernels_per_layer, kernel_size=3, padding=1, groups=nin, padding_mode='reflect') 
		self.pointwise = nn.Conv2d(nin * kernels_per_layer, nout, kernel_size=1) 
  
	def forward(self, x): 
		out = self.depthwise(x) 
		out = self.pointwise(out) 
		return out


class SpatialAttn(nn.Module):
	def __init__(self, inp_dim, hidden_sizes, num_heads, atttype='channel'):
		super(SpatialAttn, self).__init__() 
		self.inp_dim = inp_dim
		self.hidden_sizes = hidden_sizes
		self.num_heads = num_heads
		
		self.module_list = nn.ModuleList([])
		if atttype == 'channel':
			first_pool = nn.Conv2d(self.inp_dim, hidden_sizes[0], kernel_size=1, bias=True)
		elif atttype == 'dw':
			first_pool = DSConv2d(self.inp_dim, 1, hidden_sizes[0])
		for i in range(len(hidden_sizes)+1):
			if i == 0:
				self.module_list.append(first_pool)
				self.module_list.append(nn.ReLU(inplace=True))
			elif i < len(hidden_sizes):
				self.module_list.append(nn.Conv2d(hidden_sizes[i-1], hidden_sizes[i], kernel_size=1, bias=True))
				self.module_list.append(nn.ReLU(inplace=True))
			else:
				self.module_list.append(nn.Conv2d(hidden_sizes[i-1], num_heads, kernel_size=1, bias=False))
		

	def forward(self, x):
		inp=x
		for m in self.module_list:
			x = m(x)
		assert self.inp_dim % x.shape[1] == 0, "Output channels must be divisible by input number of channels"
		x = nn.Softmax(dim=-1)(x.view(x.shape[0], x.shape[1], -1)).view(x.shape)
		if x.shape[1] != self.inp_dim:
			x = x.repeat(1, self.inp_dim // x.shape[1], 1, 1)
		w = x
		x = w*inp
		x = x.sum((-1,-2))
		return x


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> Conv2dSame:
    """3x3 convolution with padding"""
    return Conv2dSame(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> Conv2dSame:
    """1x1 convolution"""
    return Conv2dSame(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(
        self,
        block: type,
        layers: List[int],
        num_classes: int = 1000,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        attn_pool: bool = False,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError(
                "replace_stride_with_dilation should be None "
                f"or a 3-element tuple, got {replace_stride_with_dilation}"
            )
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = Conv2dSame(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.attnpool = attn_pool
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        if attn_pool:
            self.avgpool = SpatialAttn(2048, [4096, 2048], 1)
            self.avgpool2 = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, Conv2dSame):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(
        self,
        block: type,
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer
            )
        )
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def _forward_impl(self, x: Tensor) -> Tensor:
        # See note [TorchScript super()]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.squeeze()
        x = self.fc(x)

        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


def resnet50(**kwargs) -> ResNet:
    """ResNet-50 with no pretrained weights (the plugins load their own file)."""
    return ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
