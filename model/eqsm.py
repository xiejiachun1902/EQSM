import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


class C_softmax(nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = dim

    def forward(self, z):
        exp_z = torch.exp(z)
        exp_sum = torch.sum(exp_z, dim=self.dim, keepdim=True)
        softmax_z = exp_z / exp_sum
        return softmax_z


class C_ReLU(torch.nn.Module):  # 相位在（0，π/2）范围的复数保留，其他置零
    def __init__(self):
        super(C_ReLU, self).__init__()

    def forward(self, x):
        # 将复数从实部虚部表示转换为极坐标表示
        amplitude = torch.abs(x)  # 计算幅度
        phase = torch.angle(x)  # 计算相位

        # 判断相位是否在 0 到 π/2 范围内，并进行处理
        phase_in_range = (phase >= 0) & (phase <= 0.5 * torch.pi)
        phase_in_range = phase_in_range.float()

        amplitude = amplitude * phase_in_range  # 不满足条件的幅值置零
        phase = phase * phase_in_range  # 不满足条件的相位置零

        # 将处理后的幅度和相位重新转换为复数的实部和虚部
        real_part = amplitude * torch.cos(phase)
        imag_part = amplitude * torch.sin(phase)

        # 构造处理后的复数张量
        output = torch.complex(real_part, imag_part)

        return output


class C_Amplitude_Norm(nn.Module):
    def __init__(self):
        super(C_Amplitude_Norm, self).__init__()

    def normalize_amplitude_phase(self, z):
        # Separate real and imaginary parts
        real_part = z.real
        imag_part = z.imag

        # Compute amplitude and phase
        amplitude = torch.sqrt(real_part ** 2 + imag_part ** 2)
        phase = torch.atan2(imag_part, real_part)

        # Normalize amplitude to 1
        amplitude = amplitude / amplitude.max()

        # Normalize phase to (0, 2*pi)
        # phase = phase % (2 * torch.tensor([3.14159]))

        # Convert back to Cartesian form
        real_part = amplitude * torch.cos(phase)
        imag_part = amplitude * torch.sin(phase)

        # Create normalized complex tensor
        normalized_z = torch.complex(real_part, imag_part)

        return normalized_z


class C_sigmoid(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, z):
        output = 1 / (1 + torch.exp(-(z + self.eps)))
        return output


class C_Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_features, in_features, dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.zeros(1, out_features, dtype=torch.cfloat), requires_grad=bias)
        nn.init.xavier_uniform_(self.weight)
        if bias:
            nn.init.xavier_uniform_(self.bias)

    def init(self, mode, mean, std):
        # Initialize weight and bias with normal distribution
        if mode == 'weight':
            nn.init.normal_(self.weight, mean=mean, std=std)
        if mode == 'bias':
            nn.init.normal_(self.bias, mean=mean, std=std)

    def forward(self, z):
        return torch.matmul(z, self.weight.T) + self.bias


class C_Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True, dilation=1, groups=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv2d = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=kernel_size, stride=stride, padding=padding,
                                bias=bias)
        # self.weight = self.conv2d.weight
        # self.bias = self.conv2d.bias
    def branch_init(self, branches):
        weight = self.conv2d.weight
        n = weight.size(0)
        k1 = weight.size(1)
        k2 = weight.size(2)
        nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
        if self.conv2d.bias is not None:
            nn.init.constant_(self.conv2d.bias, 0)
        # nn.init.constant_(self.conv2d.bias, 0)
    def init(self):
        n = self.conv2d.weight.size(0)  # 输出通道数
        fan_out = n * self.conv2d.weight.size(1) * self.conv2d.weight.size(2) * self.conv2d.weight.size(3)
        std = math.sqrt(2.0 / fan_out)
        with torch.no_grad():
            self.conv2d.weight.normal_(0, std)
            if self.conv2d.bias is not None:
                self.conv2d.bias.zero_()
    def forward(self, x):
        N, C, T, V = x.size()
        r = x.real  # data1的实部数据
        p = x.imag  # 虚部数据
        z_cat = torch.cat((r, p), dim=1)
        z_conv2d = self.conv2d(z_cat)
        r = z_conv2d[:, :self.out_channels, :, :]  # data1的实部数据
        p = z_conv2d[:, self.out_channels:, :, :]  # 虚部数据
        z_out = torch.complex(r, p)
        return z_out
class C_BatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if self.affine:
            self.weight = torch.nn.Parameter(torch.ones(num_features, dtype=torch.cfloat))
            self.bias = torch.nn.Parameter(torch.zeros(num_features, dtype=torch.cfloat))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

        self.running_mean = torch.zeros(num_features, dtype=torch.cfloat)
        self.running_var = torch.ones(num_features, dtype=torch.cfloat)

        self.reset_running_stats()
    def reset_running_stats(self):
        self.num_batches_tracked = torch.tensor(0, dtype=torch.long)
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
    def forward(self, x):
        if not x.dtype == torch.cfloat:
            x = torch.complex(x, torch.zeros_like(x))

        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            n = x.numel() / self.num_features

            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var * n / (n - 1)

            normalized = (x - mean) / torch.sqrt(var + self.eps)
        else:

            normalized = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

        if self.affine:
            normalized = normalized * self.weight + self.bias
        return normalized
    def extra_repr(self):
        return f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}, track_running_stats={self.track_running_stats}'
class C_BatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None):
        super(C_BatchNorm2d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features))
            self.register_buffer('running_var', torch.ones(num_features))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        else:
            self.register_parameter('running_mean', None)
            self.register_parameter('running_var', None)
            self.register_parameter('num_batches_tracked', None)
    def init(self, scale=1.0):
        if self.affine:
            nn.init.constant_(self.weight, scale)  # 设置 gamma 初始化为指定的 scale
            nn.init.constant_(self.bias, 0.0)      # 设置 beta 初始化为 0.0
    def forward(self, input):
        mean = input.mean(dim=(0, 2, 3), keepdim=False)
        var = input.var(dim=(0, 2, 3), unbiased=False, keepdim=False)

        if self.training:
            if self.track_running_stats:
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
                self.num_batches_tracked += 1
        normalized = (input - mean[None, :, None, None]) / torch.sqrt(var[None, :, None, None] + self.eps)
        if self.affine:
            normalized = normalized * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return normalized



class unit_ctcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super(unit_ctcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.cconv = C_Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1))

        self.cbn = C_BatchNorm2d(out_channels)
        self.crelu = C_ReLU()
        self.cconv.init()
        # bn_init(self.bn, 1)
        # conv_init(self.conv)
        self.cbn.init()

    def forward(self, x):
        x = self.cbn(self.cconv(x))
        return x


class unit_cgcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, coff_embedding=4, num_subset=3):
        super(unit_cgcn, self).__init__()
        inter_channels = out_channels // coff_embedding
        self.inter_c = inter_channels
        self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))
        nn.init.constant_(self.PA, 1e-6)
        self.A = Variable(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
        self.num_subset = num_subset

        self.conv_a = nn.ModuleList()
        self.conv_b = nn.ModuleList()
        self.conv_d = nn.ModuleList()
        for i in range(self.num_subset):
            self.conv_a.append(C_Conv2d(in_channels, inter_channels, 1))
            self.conv_b.append(C_Conv2d(in_channels, inter_channels, 1))
            self.conv_d.append(C_Conv2d(in_channels, out_channels, 1))

        if in_channels != out_channels:
            self.down = nn.Sequential(
                C_Conv2d(in_channels, out_channels, 1),
                C_BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x

        self.cbn = C_BatchNorm2d(out_channels)
        self.csoft = C_softmax(dim = 1)
        # self.soft = nn.Softmax(-2)
        self.crelu = C_ReLU()

        for m in self.modules():
            if isinstance(m, C_Conv2d):
                m.init()
                # conv_init(m)
            elif isinstance(m, C_BatchNorm2d):
                m.init(1)
                # bn_init(m, 1)
        # bn_init(self.bn, 1e-6)
        self.cbn.init(1e-6)

        for i in range(self.num_subset):
            self.conv_d[i].branch_init(self.num_subset)

    def forward(self, x):
        N, C, T, V = x.size()
        A = self.A.cuda(x.get_device())
        A = A + self.PA

        y = None
        for i in range(self.num_subset):
            # print(x.shape)
            # print(self.conv_a[i](x).shape)
            # print(self.inter_c)
            A1 = self.conv_a[i](x).permute(0, 3, 1, 2).contiguous().view(N, V, self.inter_c * T)
            A2 = self.conv_b[i](x).view(N, self.inter_c * T, V)
            A1 = self.csoft(torch.matmul(A1, A2) / A1.size(-1))  # N V V
            A1 = A1 + A[i]
            A2 = x.view(N, C * T, V)
            z = self.conv_d[i](torch.matmul(A2, A1).view(N, C, T, V))
            y = z + y if y is not None else z

        y = self.cbn(y)
        y += self.down(x)
        return y


class CSTGCN(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True):
        super(CSTGCN, self).__init__()
        self.cgcn1 = unit_cgcn(in_channels, out_channels, A)
        self.ctcn1 = unit_ctcn(out_channels, out_channels, stride=stride)
        self.crelu = C_ReLU()
        if not residual:
            self.residual = lambda x: 0

        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x

        else:
            self.residual = unit_ctcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        x = self.ctcn1(self.cgcn1(x)) + self.residual(x)
        return x



class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super(unit_tcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1))

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return x


class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, coff_embedding=4, num_subset=3):
        super(unit_gcn, self).__init__()
        inter_channels = out_channels // coff_embedding
        self.inter_c = inter_channels
        self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))
        nn.init.constant_(self.PA, 1e-6)
        self.A = Variable(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
        self.num_subset = num_subset

        self.conv_a = nn.ModuleList()
        self.conv_b = nn.ModuleList()
        self.conv_d = nn.ModuleList()
        for i in range(self.num_subset):
            self.conv_a.append(nn.Conv2d(in_channels, inter_channels, 1))
            self.conv_b.append(nn.Conv2d(in_channels, inter_channels, 1))
            self.conv_d.append(nn.Conv2d(in_channels, out_channels, 1))

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x

        self.bn = nn.BatchNorm2d(out_channels)
        self.soft = nn.Softmax(-2)
        self.relu = nn.ReLU()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)
        for i in range(self.num_subset):
            conv_branch_init(self.conv_d[i], self.num_subset)

    def forward(self, x):
        N, C, T, V = x.size()
        A = self.A.cuda(x.get_device())
        A = A + self.PA

        y = None
        for i in range(self.num_subset):
            A1 = self.conv_a[i](x).permute(0, 3, 1, 2).contiguous().view(N, V, self.inter_c * T)
            A2 = self.conv_b[i](x).view(N, self.inter_c * T, V)
            A1 = self.soft(torch.matmul(A1, A2) / A1.size(-1))  # N V V
            A1 = A1 + A[i]
            A2 = x.view(N, C * T, V)
            z = self.conv_d[i](torch.matmul(A2, A1).view(N, C, T, V))
            y = z + y if y is not None else z

        y = self.bn(y)
        y += self.down(x)
        return self.relu(y)


class STGCN(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True):
        super(STGCN, self).__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A)
        self.tcn1 = unit_tcn(out_channels, out_channels, stride=stride)
        self.relu = nn.ReLU()
        if not residual:
            self.residual = lambda x: 0

        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x

        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        x = self.tcn1(self.gcn1(x)) + self.residual(x)
        return self.relu(x)



class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()

        self.max_pool = nn.AdaptiveAvgPool2d(1)  # nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = max_out
        return self.sigmoid(out)



class Quantization(nn.Module):
    def __init__(self, mode=1):
        super(Quantization, self).__init__()
        self.mode = mode
        if mode == 1:
            self.Linear1=nn.Linear(in_features=3, out_features=8)
        elif self.mode == 2:
            self.Linear1=nn.Linear(in_features=3, out_features=16)
        elif self.mode == 3:
            self.fc = nn.Linear(3, 16)  # 留空，后续可以根据需求补充实现
        else:
            self.fc = nn.Linear(6, 8)  # 将 6 个实数映射到 8 个实数

    def forward(self, x):
        N, C, T, V = x.shape
        if self.mode == 0:
            return x
        elif self.mode == 1:
            x = x.permute(0, 2, 3, 1).contiguous().view(N * T * V, C)  # 转换为 (N*T*V, 3)
            x = self.Linear1(x)# (N*T*V, 8)

            real = x[..., :4]
            imag = x[..., 4:]
            norm_factor = torch.sqrt(torch.sum(real**2 + imag**2, dim=-1, keepdim=True) + 1e-8)
            real_normalized = real / norm_factor
            imag_normalized = imag / norm_factor
            prob_normalized = torch.complex(real_normalized, imag_normalized)# 输出形状为 (N, T, V, 4)
            prob_normalized = prob_normalized.view(N, T, V, 4).permute(0, 3, 1, 2).contiguous()# 输出形状为 (N, 4, T, V)
            return prob_normalized
        elif self.mode == 2:
            x = x.permute(0, 2, 3, 1).contiguous().view(N * T * V, C)
            x = self.Linear1(x)# (N*T*V, 16)
            real = x[..., :8]
            imag = x[..., 8:]
            norm_factor = torch.sqrt(torch.sum(real**2 + imag**2, dim=-1, keepdim=True) + 1e-8)
            real_normalized = real / norm_factor
            imag_normalized = imag / norm_factor
            prob_normalized = torch.complex(real_normalized, imag_normalized)
            prob_normalized = prob_normalized.view(N, T, V, 8).permute(0, 3, 1, 2).contiguous()
            return prob_normalized
        # elif self.mode == 3:
        #     return x

class QuantumEntanglementModule(nn.Module):
    def __init__(self,
                 input_channels_q: int,
                 num_qubits: int,
                 num_joints: int = 16,
                 entanglement_pairs: list = [],
                 input_channels_s: int = None,
                 input_channels_t: int = None,
                 attention_dim: int = 64,
                 dropout_rate: float = 0.10
                 ):
        super().__init__()

        if not (2 <= num_qubits <= 10):
            raise ValueError("num_qubits 目前仅支持2-10。")
        self.num_qubits = num_qubits
        self.num_logical_quantum_states = 2 ** num_qubits
        if input_channels_q % self.num_logical_quantum_states != 0:
            raise ValueError(
                f"输入通道数 ({input_channels_q}) 必须是逻辑基态数量 ({self.num_logical_quantum_states}) 的整数倍。"
            )
        self.input_channels_q = input_channels_q
        self.channels_per_logical_state = input_channels_q // self.num_logical_quantum_states

        self.num_joints = num_joints
        self.entanglement_pairs = entanglement_pairs
        self.num_entanglement_pairs = len(entanglement_pairs)

        self.entanglement_indices_a = torch.tensor([p[0] for p in entanglement_pairs], dtype=torch.long)
        self.entanglement_indices_b = torch.tensor([p[1] for p in entanglement_pairs], dtype=torch.long)

        self.initial_scale_factor = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self.qk_dim = input_channels_q
        self.val_dim = input_channels_q


        self.W_Q = C_Linear(input_channels_q, self.qk_dim, bias=False)
        self.W_K = C_Linear(input_channels_q, self.qk_dim, bias=False)
        self.W_V = C_Linear(input_channels_q, self.val_dim, bias=False)

        self.W_out = C_Linear(input_channels_q, input_channels_q, bias=False)

        self.complex_relu = C_ReLU()
        self.complex_softmax = C_softmax(dim=1)

        self.dropout_rate = dropout_rate
        self.dropout = nn.Dropout(self.dropout_rate) if self.dropout_rate > 0 else nn.Identity()

        self._logical_state_masks = {}
        logical_state_indices_cpu = torch.arange(self.num_logical_quantum_states, dtype=torch.long)
        for q_idx in range(self.num_qubits):
            mask_q_idx_0 = ((logical_state_indices_cpu >> q_idx) & 1) == 0
            mask_q_idx_1 = ((logical_state_indices_cpu >> q_idx) & 1) == 1
            self._logical_state_masks[q_idx] = (mask_q_idx_0, mask_q_idx_1)

        self.register_buffer('total_coherence_loss', torch.tensor(0.0))

        self.input_channels_s = input_channels_s if input_channels_s is not None else input_channels_q
        self.attention_dim = attention_dim

        self.query_proj_s = nn.Conv2d(self.input_channels_s, self.attention_dim, kernel_size=1)
        self.key_proj_q_obs_local_s = nn.Conv2d(2 * self.num_qubits, self.attention_dim, kernel_size=1)
        self.value_proj_q_content_s = nn.Conv2d(self.input_channels_q, self.input_channels_s, kernel_size=1)


        self.bn_s = nn.BatchNorm2d(self.input_channels_s)
        self.relu_s = nn.ReLU(inplace=True)

        self.input_channels_t = input_channels_t if input_channels_t is not None else input_channels_q
        self.query_proj_t = nn.Conv2d(self.input_channels_t, self.attention_dim, kernel_size=1)
        self.key_proj_q_obs_local_t = nn.Conv2d(2 * self.num_qubits, self.attention_dim, kernel_size=1)
        self.value_proj_q_content_t = nn.Conv2d(self.input_channels_q, self.input_channels_t, kernel_size=1)


        self.bn_t = nn.BatchNorm2d(self.input_channels_t)
        self.relu_t = nn.ReLU(inplace=True)

    def forward(self, x_s: torch.Tensor, x_t: torch.Tensor, x_q: torch.Tensor):

        N, C_in, T, V = x_q.shape
        _, C_s, _, _ = x_s.shape
        _, C_t, _, _ = x_t.shape

        # if C_in != self.input_channels_q:
        #     raise ValueError(f"当前的 x_q 通道数 ({C_in}) 与模块初始化时指定的不匹配 ({self.input_channels_q})。")
        # if C_s != self.input_channels_s:
        #     raise ValueError(f"当前的 x_s 通道数 ({C_s}) 与模块初始化时指定的不匹配 ({self.input_channels_s})。")
        # if C_t != self.input_channels_t:
        #     raise ValueError(f"当前的 x_t 通道数 ({C_t}) 与模块初始化时指定的不匹配 ({self.input_channels_t})。")
        # if not (x_s.shape[0] == N and x_s.shape[2] == T and x_s.shape[3] == V and
        #         x_t.shape[0] == N and x_t.shape[2] == T and x_t.shape[3] == V):
        #     raise ValueError("错误：x_s, x_t 和 x_q 的 N, T, V 维度必须完全匹配！")

        x_q_for_entanglement = self._normalize_and_scale_xq(x_q)
        x_q_new = x_q_for_entanglement.clone()

        # GQE
        if self.num_entanglement_pairs > 0:
            idx_a = self.entanglement_indices_a.to(x_q_new.device)
            idx_b = self.entanglement_indices_b.to(x_q_new.device)
            x_a_all = x_q_for_entanglement[:, :, :, idx_a]
            x_b_all = x_q_for_entanglement[:, :, :, idx_b]

            x_a_flat = x_a_all.permute(0, 2, 3, 1).reshape(-1, C_in)
            x_b_flat = x_b_all.permute(0, 2, 3, 1).reshape(-1, C_in)

            Q_a_flat = torch.complex(self.dropout(self.W_Q(x_a_flat).real), self.dropout(self.W_Q(x_a_flat).imag))
            K_b_flat = torch.complex(self.dropout(self.W_K(x_b_flat).real), self.dropout(self.W_K(x_b_flat).imag))
            V_b_flat = torch.complex(self.dropout(self.W_V(x_b_flat).real), self.dropout(self.W_V(x_b_flat).imag))

            Q_b_flat = torch.complex(self.dropout(self.W_Q(x_b_flat).real), self.dropout(self.W_Q(x_b_flat).imag))
            K_a_flat = torch.complex(self.dropout(self.W_K(x_a_flat).real), self.dropout(self.W_K(x_a_flat).imag))
            V_a_flat = torch.complex(self.dropout(self.W_V(x_a_flat).real), self.dropout(self.W_V(x_a_flat).imag))

            Q_a = Q_a_flat.reshape(N, T, self.num_entanglement_pairs, self.qk_dim).permute(0, 3, 1, 2)
            K_b = K_b_flat.reshape(N, T, self.num_entanglement_pairs, self.qk_dim).permute(0, 3, 1, 2)
            V_b = V_b_flat.reshape(N, T, self.num_entanglement_pairs, self.val_dim).permute(0, 3, 1, 2)

            Q_b = Q_b_flat.reshape(N, T, self.num_entanglement_pairs, self.qk_dim).permute(0, 3, 1, 2)
            K_a = K_a_flat.reshape(N, T, self.num_entanglement_pairs, self.qk_dim).permute(0, 3, 1, 2)
            V_a = V_a_flat.reshape(N, T, self.num_entanglement_pairs, self.val_dim).permute(0, 3, 1, 2)

            attention_scores_ab = torch.sum(Q_a * K_b.conj(), dim=1, keepdim=True) / (self.qk_dim ** 0.5)
            attention_scores_ba = torch.sum(Q_b * K_a.conj(), dim=1, keepdim=True) / (self.qk_dim ** 0.5)
            attention_weights_ab = self.complex_softmax(attention_scores_ab.expand(-1, self.val_dim, -1, -1))
            attention_weights_ba = self.complex_softmax(attention_scores_ba.expand(-1, self.val_dim, -1, -1))


            x_a_fused_input = x_a_all + attention_weights_ab * V_b
            x_b_fused_input = x_b_all + attention_weights_ba * V_a

            x_a_fused_flat = x_a_fused_input.permute(0, 2, 3, 1).reshape(-1, self.input_channels_q)
            x_b_fused_flat = x_b_fused_input.permute(0, 2, 3, 1).reshape(-1, self.input_channels_q)

            x_a_prime_flat = torch.complex(self.dropout(self.W_out(x_a_fused_flat).real),
                                           self.dropout(self.W_out(x_a_fused_flat).imag))
            x_b_prime_flat = torch.complex(self.dropout(self.W_out(x_b_fused_flat).real),
                                           self.dropout(self.W_out(x_b_fused_flat).imag))
            x_a_prime = self.complex_relu(
                x_a_prime_flat.reshape(N, T, self.num_entanglement_pairs, self.input_channels_q).permute(0, 3, 1, 2))
            x_b_prime = self.complex_relu(
                x_b_prime_flat.reshape(N, T, self.num_entanglement_pairs, self.input_channels_q).permute(0, 3, 1, 2))

            x_q_new[:, :, :, idx_a] = x_a_prime
            x_q_new[:, :, :, idx_b] = x_b_prime
        else:
            x_q_new = x_q_for_entanglement

        # GQO
        key_q_obs = self._get_local_observation_key(x_q_new)
        x_s_new = self.q2r(x_s, x_q_new, key_q_obs, stream_type='s')
        x_t_new = self.q2r(x_t, x_q_new, key_q_obs, stream_type='t')

        return x_s_new, x_t_new, x_q_new

    def _normalize_and_scale_xq(self, x_q: torch.Tensor):
        sum_of_squared_magnitudes = torch.sum(x_q.real ** 2 + x_q.imag ** 2, dim=1, keepdim=True)
        norm_factor_initial = torch.sqrt(sum_of_squared_magnitudes + 1e-8)
        x_q_normalized = x_q / norm_factor_initial
        return x_q_normalized * self.initial_scale_factor

    def _get_local_observation_key(self, x_q: torch.Tensor) -> torch.Tensor:
        """
        计算局部观测概率（每个量子比特的 0/1 态概率）。
        该函数现在仅接受 x_q 作为输入，并直接使用类属性 self.num_qubits 等。

        输入参数：
        x_q: (N, C_in, T, V) 复数流输入

        输出: (N, 2 * self.num_qubits, T, V) 实数张量
        """
        N, C_in, T, V = x_q.shape

        num_logical_states = self.num_logical_quantum_states # 2 ** num_qubits
        channels_per_state = self.channels_per_logical_state # input_channels_q // self.num_logical_quantum_states

        x_q_reshaped_for_probs = x_q.view(N, num_logical_states, channels_per_state, T, V)

        probs_logical_states = torch.sum(torch.abs(x_q_reshaped_for_probs) ** 2, dim=2)

        all_local_bit_probs = []

        for q_idx in range(self.num_qubits):
            mask_q_idx_0, mask_q_idx_1 = self._logical_state_masks[q_idx]

            mask_q_idx_0 = mask_q_idx_0.to(x_q.device)
            mask_q_idx_1 = mask_q_idx_1.to(x_q.device)

            P_q_idx_0 = torch.sum(probs_logical_states[:, mask_q_idx_0, :, :], dim=1)
            P_q_idx_1 = torch.sum(probs_logical_states[:, mask_q_idx_1, :, :], dim=1)

            local_bit_prob = torch.stack([P_q_idx_0, P_q_idx_1], dim=1)
            all_local_bit_probs.append(local_bit_prob)

        local_probs_stacked = torch.cat(all_local_bit_probs, dim=1)

        return local_probs_stacked
    def q2r(self, x_real: torch.Tensor, x_q: torch.Tensor, key_q_obs: torch.Tensor,
                                 stream_type: str):
        # quantum to real-value stream
        if stream_type == 's':
            query_proj = self.query_proj_s
            key_proj_q = self.key_proj_q_obs_local_s
            value_proj_q = self.value_proj_q_content_s
            bn_layer = self.bn_s
            relu_layer = self.relu_s
        elif stream_type == 't':
            query_proj = self.query_proj_t
            key_proj_q = self.key_proj_q_obs_local_t
            value_proj_q = self.value_proj_q_content_t
            bn_layer = self.bn_t
            relu_layer = self.relu_t
        else:
            raise ValueError("Invalid stream_type. Must be 'p' or 'm'.")

        N, _, T, V = x_real.shape
        attention_dim = self.attention_dim

        query = query_proj(x_real)  # (N, attention_dim, T, V)

        key = key_proj_q(key_q_obs)  # (N, attention_dim, T, V)

        x_q_magnitude = torch.abs(x_q)  # (N, C_q, T, V)
        projected_value = value_proj_q(x_q_magnitude)  # (N, C_real, T, V)

        attention_scores_raw = torch.sum(query * key, dim=1, keepdim=True) / (attention_dim ** 0.5)
        attention_weights = F.softmax(attention_scores_raw, dim=1)

        weighted_value = attention_weights * projected_value
        x_real_new = x_real + weighted_value

        return bn_layer(x_real_new)


class Model(nn.Module):
    def __init__(self, num_class=4, num_point=16,
                 num_constraints=31, graph=None,
                 graph_args=dict(),
                 in_channels_s=3,
                 in_channels_t=8,):
        super(Model, self).__init__()
        self.lambda_coherence = lambda_coherence
        if graph is None:
            raise ValueError()
        else:
            Graph = import_class(graph)
            self.graph = Graph(**graph_args)

        A = self.graph.A

        self.data_q=Quantization(mode=1)

        self.l1_q = CSTGCN(4, 64, A)
        self.l2_q = CSTGCN(64, 64, A)
        self.l3_q = CSTGCN(64, 64, A)

        self.l4_q = CSTGCN(64, 128, A, stride=2)
        self.l5_q = CSTGCN(128, 128, A)
        self.l6_q = CSTGCN(128, 128, A)

        self.l7_q = CSTGCN(128, 256, A, stride=2)
        self.l8_q = CSTGCN(256, 256, A)
        self.l9_q = CSTGCN(256, 256, A)

        self.fc1_classifier_q = nn.Linear(512, num_class)

        QE_List = [(4, 7), (5, 8), (6, 9),(10, 13), (11, 14),(12,15)]

        self.Q1 = QuantumEntanglementModule(64, 3, 16, QE_List)
        self.Q2 = QuantumEntanglementModule(128, 3, 16, QE_List)
        self.Q3 = QuantumEntanglementModule(256, 3, 16, QE_List)


        self.data_bn_s = nn.BatchNorm1d(in_channels_s * num_point)
        self.data_bn_t = nn.BatchNorm1d(in_channels_t * num_point)

        self.l1_s = STGCN(in_channels_s, 64, A, residual=False)
        self.l1_t = STGCN(in_channels_t, 64, A, residual=False)

        self.l2_s = STGCN(64, 64, A)
        self.l3_s = STGCN(64, 64, A)
        self.l4_s = STGCN(64, 64, A)
        self.l5_s = STGCN(64, 128, A, stride=2)
        self.l6_s = STGCN(128, 128, A)
        self.l7_s = STGCN(128, 128, A)
        self.l8_s = STGCN(128, 256, A, stride=2)
        self.l9_s = STGCN(256, 256, A)
        self.l10_s = STGCN(256, 256, A)


        self.l2_t = STGCN(64, 64, A)
        self.l3_t = STGCN(64, 64, A)
        self.l4_t = STGCN(64, 64, A)
        self.l5_t = STGCN(64, 128, A, stride=2)
        self.l6_t = STGCN(128, 128, A)
        self.l7_t = STGCN(128, 128, A)
        self.l8_t = STGCN(128, 256, A, stride=2)
        self.l9_t = STGCN(256, 256, A)
        self.l10_t = STGCN(256, 256, A)

        self.fc1_classifier_s = nn.Linear(256, num_class)
        self.fc1_classifier_t = nn.Linear(256, num_class)
        self.fc2_aff = nn.Linear(256, num_constraints * 48)

        nn.init.normal_(self.fc1_classifier_t.weight, 0, math.sqrt(2. / num_class))
        nn.init.normal_(self.fc1_classifier_s.weight, 0, math.sqrt(2. / num_class))
        nn.init.normal_(self.fc2_aff.weight, 0, math.sqrt(2. / (num_constraints * 48)))
        bn_init(self.data_bn_s, 1)
        bn_init(self.data_bn_t, 1)

    def forward(self, x_s, x_t):
        loss = 0
        N, C_s, T, V, M = x_s.size()
        N, C_t, T, V, M = x_t.size()

        x_s = x_s.view(N, C_s, T, V * M)
        x_s = x_s.permute(0, 1, 3, 2).contiguous().view(N, M * V * C_s, T)
        x_s = self.data_bn_s(x_s)
        x_s = x_s.view(N, C_s, V, T).permute(0, 1, 3, 2).contiguous().view(N, C_s, T, V * M)

        x_t = x_t.view(N, C_t, T, V * M)
        x_t = x_t.permute(0, 1, 3, 2).contiguous().view(N, M * V * C_t, T)
        x_t = self.data_bn_t(x_t)
        x_t = x_t.view(N, C_t, V, T).permute(0, 1, 3, 2).contiguous().view(N, C_t, T, V * M)

        x_q = self.data_q(x_s)

        # stage 1
        x_s = self.l1_s(x_s)
        x_s = self.l2_s(x_s)
        x_s = self.l3_s(x_s)
        x_s = self.l4_s(x_s)

        x_t = self.l1_t(x_t)
        x_t = self.l2_t(x_t)
        x_t = self.l3_t(x_t)
        x_t = self.l4_t(x_t)

        x_q = self.l1_q(x_q)
        x_q = self.l2_q(x_q)
        x_q = self.l3_q(x_q)

        x_s, x_t, x_q = self.Q1(x_s, x_t, x_q)

        # stage 2
        x_s = self.l5_s(x_s)
        x_s = self.l6_s(x_s)
        x_s = self.l7_s(x_s)

        x_t = self.l5_t(x_t)
        x_t = self.l6_t(x_t)
        x_t = self.l7_t(x_t)

        x_q = self.l4_q(x_q)
        x_q = self.l5_q(x_q)
        x_q = self.l6_q(x_q)

        x_s, x_t, x_q = self.Q2(x_s, x_t, x_q)

        # stage 3
        x_s = self.l8_s(x_s)
        x_s = self.l9_s(x_s)
        x_s = self.l10_s(x_s)

        x_t = self.l8_t(x_t)
        x_t = self.l9_t(x_t)
        x_t = self.l10_t(x_t)

        x_q = self.l7_q(x_q)
        x_q = self.l8_q(x_q)
        x_q = self.l9_q(x_q)

        x_s, x_t, x_q = self.Q3(x_s, x_t, x_q)

        c_new_s = x_s.size(1)
        x_s = x_s.view(N, M, c_new_s, -1)
        x_s = x_s.mean(3).mean(1)

        c_new_t = x_t.size(1)
        x_t = x_t.view(N, M, c_new_t, -1)
        x_t = x_t.mean(3).mean(1)

        a = x_q.real
        b = x_q.imag
        x_q = torch.cat((a,b),dim=1)

        c_new_q = x_q.size(1)
        x_q = x_q.view(N, M, c_new_q, -1)
        x_q = x_q.mean(3).mean(1)

        return self.fc1_classifier_s(x_s), self.fc1_classifier_t(x_t)


if __name__ == '__main__':
    import sys
    import os

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model = Model(
        num_class=4,
        num_point=16,
        num_constraints=31,
        in_channels_s=3,
        in_channels_t=8,
        graph='graph.EGait.Graph',
        graph_args={'labeling_mode': 'spatial'}
    )

    model = model.cuda()
    model.eval()

    N, T, V, M = 32, 48, 16, 1
    C_s, C_t = 3, 8

    x_s = torch.randn(N, C_s, T, V, M).cuda()
    x_t = torch.randn(N, C_t, T, V, M).cuda()

    try:
        from torchinfo import summary

        print("正在生成网络结构详情，请稍候...")
        # depth=4 控制展开的层级深度，你可以根据需要改为更深 (如 6) 或更浅
        summary(model,
                input_data=(x_s, x_t),
                depth=6,
                col_names=("input_size", "output_size", "num_params", "mult_adds"),
                verbose=1)
    except ImportError:
        print("\n[注意] 未检测到 torchinfo 库，请运行 pip install torchinfo 获取结构表格。")

    try:
        from thop import profile, clever_format

        flops, params = profile(model, inputs=(x_s, x_t), verbose=False)
        flops_str, params_str = clever_format([flops, params], "%.3f")
        print("\n" + "=" * 60)
        print(f"THOP 计算的总 FLOPs (N={N}): {flops_str}")
        print(f"THOP 计算的总参数量:      {params_str}")
        print("=" * 60)
    except ImportError:
        pass