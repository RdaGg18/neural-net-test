import torch
import torch.nn as nn
import torch.nn.functional as F

class LearnableLeakySin(nn.Module):
    def __init__(self, learnable_amount, a_start=0.1, w_start=1):
        super().__init__()
        self.a = nn.Parameter(torch.full((learnable_amount,), float(a_start)))
        self.w = nn.Parameter(torch.full((learnable_amount,), float(w_start)))

    def forward(self, x):
        leaky_relu_part = torch.where(x > 0, x, self.a * x)

        return leaky_relu_part + torch.sin(self.w * x)

class Netwrok(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.convolution_l1 = nn.Conv2d(1, 3, 2) # 1 Channel, 3 Channel Out, 2x2 Edge Detection
        self.convolution_l2 = nn.Conv2d(3, 9, 4) # 3 Input Channel, 9 Output Channel, 4x4 Edge Detection
        self.convolution_l3 = nn.Conv2d(9, 9, 4) # 9 Input Channel, 9 Output Channel, 4x4 Edge Detection

        self.linear_l4      = nn.Linear(9, 72)
        self.linear_l5      = nn.Linear(72, 18)
        self.linear_l6      = nn.Linear(18, 3)
        self.linear_l7      = nn.Linear(3, 10)

    def forward(self, input, return_embedding=False):
        c1 = F.leaky_relu(self.convolution_l1(input), 0.1)
        #print(c1.shape)
        s2 = F.max_pool2d(c1, 2)
        c3 = F.leaky_relu(self.convolution_l2(s2), 0.1)
        s4 = F.max_pool2d(c3, 2)
        c5 = F.leaky_relu(self.convolution_l3(s4), 0.1)
        #print(c5.shape)
        s6 = F.max_pool2d(c5, 2)
        #print(s6.shape)

        s7 = torch.flatten(s6, 1)

        f8  = F.leaky_relu(self.linear_l4(s7), 0.1)
        f9  = F.leaky_relu(self.linear_l5(f8), 0.1)
        f10 = F.leaky_relu(self.linear_l6(f9), 0.5)

        output = self.linear_l7(f10)

        if return_embedding:
            return f10, output

        return output