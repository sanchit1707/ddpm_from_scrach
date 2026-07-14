import torch as t
import torch.nn as nn 


class DownBlock(nn.Module):
    def __init__(self,in_channels,out_channels,t_embedding,down_sample=True,num_head=4,nums_layers=1):
        super().__init__()
        self.nums_layers=nums_layers
        self.down_sample=down_sample
        self.resnet_convolution_first=nn.ModuleList(
           [ nn.Sequential(
                nn.GroupNorm(8,in_channels if i==0 else out_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels if i==0 else out_channels,out_channels,kernel_size=3,stride=1,padding=1)
                
            )for i in range(nums_layers)]
        )
        self.t_embed=nn.ModuleList([nn.Sequential(nn.SiLU(),nn.Linear(self.t_embed,out_channels))for i in range(nums_layers)])
        self.resnet_convolution_second=nn.ModuleList([
            nn.Sequential(nn.GroupNorm(8,out_channels),
                          nn.SiLU(),
                          nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=1,padding=1))for _ in range(nums_layers)
        ])
        


