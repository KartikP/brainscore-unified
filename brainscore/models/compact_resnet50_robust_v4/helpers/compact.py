"""The network of the brainscore_vision plugin compact_resnet50_robust_V4 (its model.py), copied unchanged;
its unused class SeparableConv2d is left out."""
import torch.nn as nn
import torch.nn.functional as F


class CompactModel(nn.Module):
    def __init__(self):
        super(CompactModel, self).__init__()
        nums_filters = [50,50,50,100,100]
        num_neurons = 88

        self.layer0_conv = nn.Conv2d(3, nums_filters[0], kernel_size=(5,5), stride=1, padding='same', bias=True)  # Convolutional layer
        self.layer0_bn = nn.BatchNorm2d(num_features=nums_filters[0])
        self.layer0_act = nn.ReLU()
        self.layer1_conv_depth = nn.Conv2d(nums_filters[0], nums_filters[0], kernel_size=(5,5), stride=2, padding=0, groups=nums_filters[0], bias=False)
        self.layer1_conv_point = nn.Conv2d(nums_filters[0], nums_filters[1], kernel_size=1, stride=1, padding=0, bias=True)
        self.layer1_bn = nn.BatchNorm2d(num_features=nums_filters[1])
        self.layer1_act = nn.ReLU()
        self.layer2_conv_depth = nn.Conv2d(nums_filters[1], nums_filters[1], kernel_size=(5,5), stride=2, padding=0, groups=nums_filters[1], bias=False)
        self.layer2_conv_point = nn.Conv2d(nums_filters[1], nums_filters[2], kernel_size=1, stride=1, padding=0, bias=True)
        self.layer2_bn = nn.BatchNorm2d(num_features=nums_filters[2])
        self.layer2_act = nn.ReLU()
        self.layer3_conv_depth = nn.Conv2d(nums_filters[2], nums_filters[2], kernel_size=5, stride=1, padding='same', groups=nums_filters[2], bias=False)
        self.layer3_conv_point = nn.Conv2d(nums_filters[2], nums_filters[3], kernel_size=1, stride=1, padding=0, bias=True)
        self.layer3_bn = nn.BatchNorm2d(num_features=nums_filters[3])
        self.layer3_act = nn.ReLU()
        self.layer4_conv_depth = nn.Conv2d(nums_filters[3], nums_filters[3], kernel_size=5, stride=1, padding='same', groups=nums_filters[3], bias=False)
        self.layer4_conv_point = nn.Conv2d(nums_filters[3], nums_filters[4], kernel_size=1, stride=1, padding=0, bias=True)
        self.layer4_bn = nn.BatchNorm2d(num_features=nums_filters[4])
        self.layer4_act = nn.ReLU()
        self.mixing_stage = nn.Conv2d(nums_filters[4], num_neurons, kernel_size=(1,1), stride=1, padding='same')
        self.spatial_pool_stage = nn.Conv2d(num_neurons, num_neurons, kernel_size=(28,28), stride=1, groups=num_neurons)


    def forward(self, x):

        # preprocessing (and reversing some preprocessing from BrainScore to fit compact model preprocessing)
        x = x[:, :, ::2, ::2]

        means_normalize = [0.485, 0.456, 0.406]
        stds_normalize = [0.229, 0.224, 0.225]
        x[:,0,:,:] = stds_normalize[0] * x[:,0,:,:] + means_normalize[0]
        x[:,1,:,:] = stds_normalize[1] * x[:,1,:,:] + means_normalize[1]
        x[:,2,:,:] = stds_normalize[2] * x[:,2,:,:] + means_normalize[2]
        x = 256. * x  # convert to pixel intensities uint8 (0 to 255)

        rgb_vals = [116.222, 109.270, 100.381]
        for ichannel in range(3):  # recenter
            x[:,ichannel,:,:] = x[:,ichannel,:,:] - rgb_vals[-ichannel]  # pytorch in bgr

        x = self.layer0_act(self.layer0_bn(self.layer0_conv(x)))
        x = F.pad(x, (1,3,1,3))
        x = self.layer1_act(self.layer1_bn(self.layer1_conv_point(self.layer1_conv_depth(x))))
        x = F.pad(x, (1,3,1,3))
        x = self.layer2_act(self.layer2_bn(self.layer2_conv_point(self.layer2_conv_depth(x))))
        x = self.layer3_act(self.layer3_bn(self.layer3_conv_point(self.layer3_conv_depth(x))))
        x = self.layer4_act(self.layer4_bn(self.layer4_conv_point(self.layer4_conv_depth(x))))
        x = self.spatial_pool_stage(self.mixing_stage(x))

        return x
