import torch
import torch.nn as nn
import numbers
from einops import rearrange  # 用于方便地重排张量的库
 
# 将四维张量 (batch_size, channels, height, width) 转换为三维 (batch_size, height*width, channels)
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')
 
# 将三维张量 (batch_size, height*width, channels) 转换回四维 (batch_size, channels, height, width)
def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
 
# 带有 bias 的 LayerNorm 实现
class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)  # 规范化形状参数
 
        assert len(normalized_shape) == 1  # 确保是1D输入
 
        # 创建可训练参数 weight 和 bias
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape
 
    # 前向传播
    def forward(self, x):
        mu = x.mean(-1, keepdim=True)  # 计算每个样本的均值
        sigma = x.var(-1, keepdim=True, unbiased=False)  # 计算每个样本的方差
        # 进行归一化，并通过可训练的 weight 和 bias 调整
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
 
# 不带 bias 的 LayerNorm 实现
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
 
        assert len(normalized_shape) == 1  # 确保是1D输入
 
        # 只有 weight 参数，没有 bias
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape
 
    # 前向传播
    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)  # 计算方差
        # 进行归一化，并通过可训练的 weight 调整
        return x / torch.sqrt(sigma + 1e-5) * self.weight
 
# LayerNorm 包装类，支持 BiasFree 和 WithBias 两种 LayerNorm 类型
class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)  # 使用不带 bias 的 LayerNorm
        else:
            self.body = WithBias_LayerNorm(dim)  # 使用带 bias 的 LayerNorm
 
    # 前向传播，先将输入转换为 3D 进行 LayerNorm，再转换回原来的维度
    def forward(self, x):
        h, w = x.shape[-2:]  # 获取输入的高度和宽度
        return to_4d(self.body(to_3d(x)), h, w)
 
# FSAS 是核心模块，包含多个卷积操作和傅里叶变换
class FSAS(nn.Module):
    def __init__(self, dim, bias=False):
        super(FSAS, self).__init__()
 
        # 将输入通道数扩展到6倍 (for Q, K, V)
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        # 使用深度可分离卷积对Q, K, V进行特征提取
        self.to_hidden_dw = nn.Conv2d(dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias)
 
        # 输出的线性投影，最终将维度恢复到输入的dim
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
 
        # LayerNorm，用于规范化 (这里是使用 WithBias 的版本)
        self.norm = LayerNorm(dim * 2, LayerNorm_type='WithBias')
 
        self.patch_size = 8  # patch size，用于对 Q, K 做局部 FFT
 
    # 前向传播
    def forward(self, x):
        # 使用 1x1 卷积扩展通道 (6倍扩展，用于 Q, K, V)
        hidden = self.to_hidden(x)
 
        # 使用深度卷积进一步提取 Q, K, V
        q, k, v = self.to_hidden_dw(hidden).chunk(3, dim=1)  # 按通道将 hidden 切成 Q, K, V
 
        # 对Q, K进行局部分块 (patch-wise)，方便后续进行局部FFT
        q_patch = rearrange(q, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
        k_patch = rearrange(k, 'b c (h patch1) (w patch2) -> b c h w patch1 patch2', patch1=self.patch_size,
                            patch2=self.patch_size)
 
        # 对Q, K进行2D FFT变换
        q_fft = torch.fft.rfft2(q_patch.float())
        k_fft = torch.fft.rfft2(k_patch.float())
 
        # 进行点乘（傅里叶域中的乘法）
        out = q_fft * k_fft
        # 对结果进行逆傅里叶变换回到时域
        out = torch.fft.irfft2(out, s=(self.patch_size, self.patch_size))
 
        # 恢复到原始分辨率
        out = rearrange(out, 'b c h w patch1 patch2 -> b c (h patch1) (w patch2)', patch1=self.patch_size,
                        patch2=self.patch_size)
 
        # 对结果进行 LayerNorm
        out = self.norm(out)
 
        # V 与 经过 FFT 后的 QK 相乘，产生最终输出
        output = v * out
        # 通过 1x1 卷积将维度还原回输入的维度
        output = self.project_out(output)
 
        return output
 
def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p
 
 
class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation
 
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
 
    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))
 
    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
 
 
class Bottleneck_FSAS(nn.Module):
    """Standard bottleneck."""
 
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = FSAS(c_)
        self.add = shortcut and c1 == c2
 
    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""
 
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck_FSAS(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
 
# 在c3k=True时，使用C3k2_PCFN特征融合，为false的时候我们使用普通的Bottleneck提取特征

class C3k2_FSAS(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""
 
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )
 
 
 
# 测试代码
if __name__ =='__main__':
    stars_Block =FSAS(256)  # 实例化 FSAS 模块，输入维度为256
    # 创建一个输入张量，形状为 (batch_size, C, H, W)
    batch_size = 8
    input_tensor = torch.randn(batch_size, 256, 64, 64)
    # 运行模型并打印输入和输出的形状
    output_tensor = stars_Block(input_tensor)
    print("Input shape:", input_tensor.shape)
    print("Output shape:", output_tensor.shape)