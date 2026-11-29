import torch
import torch.nn as nn
import numpy as np
from pesq import pesq
from torch_pesq import PesqLoss


class HybridLoss(nn.Module):
    def __init__(
            self,
            n_fft=512,
            hop_len=256,
            win_len=512,
            compress_factor=0.3,
            eps=1e-12,
            lamda_ri=30,
            lamda_mag=70,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.window = torch.hann_window(win_len)
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag

    def forward(self, y_pred, y_true):
        assert y_pred.shape == y_true.shape

        device = y_true.device

        pred_stft = torch.stft(y_pred, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)
        true_stft = torch.stft(y_true, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)

        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
        imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)
        mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # SISNR loss
        y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (
                    torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)
        sisnr = - 2 * torch.log10(
            torch.norm(y_norm, dim=-1, keepdim=True) /
            torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(self.eps) +
            self.eps
        ).mean()

        return self.lamda_ri * (real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr


class HybridLoss_Mask(nn.Module):
    def __init__(
            self,
            n_fft=512,
            hop_len=256,
            win_len=512,
            compress_factor=0.3,
            eps=1e-12,
            lamda_ri=30,
            lamda_mag=70):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.window = torch.hann_window(win_len)
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag

    def forward(self, y_pred, y_true, lengths=None):
        assert y_pred.shape == y_true.shape
        device = y_true.device

        if lengths is not None:
            # mask shape: [batch, T]
            max_len = y_true.shape[-1]
            mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
            mask = mask.float()
        else:
            mask = None

        # 时域loss加mask
        if mask is not None:
            # 保证padding部分不参与loss
            y_pred_masked = y_pred * mask
            y_true_masked = y_true * mask
        else:
            y_pred_masked = y_pred
            y_true_masked = y_true

        pred_stft = torch.stft(y_pred_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)
        true_stft = torch.stft(y_true_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)

        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        # 频域loss加mask
        if mask is not None:
            # mask下采样到stft帧数
            # stft帧数 = 1 + (T - win_len)//hop_len
            stft_len = pred_stft.shape[-2]
            mask_stft = mask[..., :self.win_len + (stft_len - 1) * self.hop_len:self.hop_len]
            mask_stft = mask_stft.unsqueeze(-1)  # [B, F, 1]
        else:
            mask_stft = None

        if mask_stft is not None:
            real_loss = ((pred_stft_c.real - true_stft_c.real) ** 2 * mask_stft).sum() / mask_stft.sum()
            imag_loss = ((pred_stft_c.imag - true_stft_c.imag) ** 2 * mask_stft).sum() / mask_stft.sum()
            mag_loss = ((pred_mag ** self.c - true_mag ** self.c) ** 2 * mask_stft).sum() / mask_stft.sum()
        else:
            real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
            imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)
            mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # SISNR loss加mask
        if mask is not None:
            # 对每个batch分别按真实长度计算
            sisnr_list = []
            for i in range(y_true.shape[0]):
                valid_len = lengths[i]
                y_true_i = y_true[i, :valid_len]
                y_pred_i = y_pred[i, :valid_len]
                y_norm = torch.sum(y_true_i * y_pred_i) * y_true_i / (torch.sum(y_true_i ** 2) + 1e-8)
                sisnr = -2 * torch.log10(
                    torch.norm(y_norm) / torch.norm(y_pred_i - y_norm).clamp(self.eps) + self.eps
                )
                sisnr_list.append(sisnr)
            sisnr = torch.stack(sisnr_list).mean()
        else:
            y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (
                    torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)
            sisnr = -2 * torch.log10(
                torch.norm(y_norm, dim=-1, keepdim=True) / torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(
                    self.eps) + self.eps
            ).mean()

        return self.lamda_ri * (real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr


class STFTLoss(nn.Module):
    def __init__(self, n_fft=1024, hop_len=120, win_len=600, window="hann_window"):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.register_buffer("window", getattr(torch, window)(win_len))

    def loss_spectral_convergence(self, x_mag, y_mag):
        return torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro")

    def loss_log_magnitude(self, x_mag, y_mag):
        return torch.nn.functional.l1_loss(torch.log(y_mag), torch.log(x_mag))

    def forward(self, x, y):
        """x, y: (B, T), in time domain"""
        x = torch.stft(x, self.n_fft, self.hop_len, self.win_len, self.window.to(x.device), return_complex=True)
        y = torch.stft(y, self.n_fft, self.hop_len, self.win_len, self.window.to(x.device), return_complex=True)
        x_mag = torch.abs(x).clamp(1e-8)
        y_mag = torch.abs(y).clamp(1e-8)

        sc_loss = self.loss_spectral_convergence(x_mag, y_mag)
        mag_loss = self.loss_log_magnitude(x_mag, y_mag)
        loss = sc_loss + mag_loss

        return loss


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
            self,
            fft_sizes=[2048, 1024, 512],
            hop_sizes=[240, 120, 50],
            win_lengths=[1200, 600, 240],
            window="hann_window",
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        self.stft_losses = nn.ModuleList()
        for fs, hs, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses += [STFTLoss(fs, hs, wl, window)]

    def forward(self, x, y):
        loss = 0.0
        for f in self.stft_losses:
            loss += f(x, y)
        loss /= len(self.stft_losses)
        return loss


##============================test区域==================================
## 通过幅度先试试
class HybridLoss_Mask_relu(nn.Module):
    def __init__(
            self,
            n_fft=512,
            hop_len=256,
            win_len=512,
            compress_factor=0.3,
            eps=1e-12,
            lamda_ri=30,
            lamda_mag=70,
            relu_penalty_weight=5.0,  # 新增这一个参数
            p=0.3
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.window = torch.hann_window(win_len)
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag
        self.relu_penalty_weight = relu_penalty_weight  # 新增
        self.p = p

    def forward(self, y_pred, y_true, lengths=None):
        assert y_pred.shape == y_true.shape
        device = y_true.device

        if lengths is not None:
            # mask shape: [batch, T]
            max_len = y_true.shape[-1]
            mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
            mask = mask.float()
        else:
            mask = None

        # 时域loss加mask
        if mask is not None:
            # 保证padding部分不参与loss
            y_pred_masked = y_pred * mask
            y_true_masked = y_true * mask
        else:
            y_pred_masked = y_pred
            y_true_masked = y_true

        pred_stft = torch.stft(y_pred_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)
        true_stft = torch.stft(y_true_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)

        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        # 频域loss加mask
        if mask is not None:
            # mask下采样到stft帧数
            # stft帧数 = 1 + (T - win_len)//hop_len
            stft_len = pred_stft.shape[-2]
            mask_stft = mask[..., :self.win_len + (stft_len - 1) * self.hop_len:self.hop_len]
            mask_stft = mask_stft.unsqueeze(-1)  # [B, F, 1]
        else:
            mask_stft = None

        if mask_stft is not None:
            real_loss = ((pred_stft_c.real - true_stft_c.real) ** 2 * mask_stft).sum() / mask_stft.sum()
            imag_loss = ((pred_stft_c.imag - true_stft_c.imag) ** 2 * mask_stft).sum() / mask_stft.sum()
            mag_loss = ((pred_mag ** self.c - true_mag ** self.c) ** 2 * mask_stft).sum() / mask_stft.sum()
        else:
            real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
            imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)
            mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # SISNR loss加mask
        if mask is not None:
            # 对每个batch分别按真实长度计算
            sisnr_list = []
            for i in range(y_true.shape[0]):
                valid_len = lengths[i]
                y_true_i = y_true[i, :valid_len]
                y_pred_i = y_pred[i, :valid_len]
                y_norm = torch.sum(y_true_i * y_pred_i) * y_true_i / (torch.sum(y_true_i ** 2) + 1e-8)
                sisnr = -2 * torch.log10(
                    torch.norm(y_norm) / torch.norm(y_pred_i - y_norm).clamp(self.eps) + self.eps
                )
                sisnr_list.append(sisnr)
            sisnr = torch.stack(sisnr_list).mean()
        else:
            y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (
                    torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)
            sisnr = -2 * torch.log10(
                torch.norm(y_norm, dim=-1, keepdim=True) / torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(
                    self.eps) + self.eps
            ).mean()
        compressed_target = torch.pow(torch.abs(y_true) + 1e-10, self.p)
        compressed_estimated = torch.pow(torch.abs(y_pred) + 1e-10, self.p)
        excess = torch.relu(torch.abs(compressed_target) - torch.abs(compressed_estimated))
        # excess = torch.relu(torch.abs(y_true) - torch.abs(y_pred))
        if mask is not None:
            relu_penalty = (excess * mask).sum() / mask.sum()
        else:
            relu_penalty = excess.mean()
        return self.lamda_ri * (
                    real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr + self.relu_penalty_weight * relu_penalty


class HybridLoss_Mask_pesq(nn.Module):
    def __init__(
            self,
            n_fft=512,
            hop_len=256,
            win_len=512,
            compress_factor=0.3,
            eps=1e-12,
            lamda_ri=30,
            lamda_mag=70,
            lamda_pesq=0.1,
            pesq_factor=0.5
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.window = torch.hann_window(win_len)
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag
        self.lamda_pesq = lamda_pesq

        # 使用默认的nbarks=49，避免维度不匹配
        self.pesq_loss = PesqLoss(
            factor=pesq_factor,
            sample_rate=16000,  # 您的数据是16kHz
            nbarks=49,  # 使用默认值49，不要改成32！
            win_length=512,
            n_fft=512,
            hop_length=256
        )

    def forward(self, y_pred, y_true, lengths=None):
        # ... 原有的loss计算保持不变 ...
        assert y_pred.shape == y_true.shape
        device = y_true.device

        if lengths is not None:
            max_len = y_true.shape[-1]
            mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
            mask = mask.float()
        else:
            mask = None

        # 原有loss计算（保持不变）
        if mask is not None:
            y_pred_masked = y_pred * mask
            y_true_masked = y_true * mask
        else:
            y_pred_masked = y_pred
            y_true_masked = y_true

        pred_stft = torch.stft(y_pred_masked, self.n_fft, self.hop_len, self.win_len,
                               self.window.to(device), return_complex=True)
        true_stft = torch.stft(y_true_masked, self.n_fft, self.hop_len, self.win_len,
                               self.window.to(device), return_complex=True)

        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        if mask is not None:
            stft_len = pred_stft.shape[-2]
            mask_stft = mask[..., :self.win_len + (stft_len - 1) * self.hop_len:self.hop_len]
            mask_stft = mask_stft.unsqueeze(-1)
        else:
            mask_stft = None

        if mask_stft is not None:
            real_loss = ((pred_stft_c.real - true_stft_c.real) ** 2 * mask_stft).sum() / mask_stft.sum()
            imag_loss = ((pred_stft_c.imag - true_stft_c.imag) ** 2 * mask_stft).sum() / mask_stft.sum()
            mag_loss = ((pred_mag ** self.c - true_mag ** self.c) ** 2 * mask_stft).sum() / mask_stft.sum()
        else:
            real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
            imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)
            mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # SI-SNR
        if mask is not None:
            sisnr_list = []
            for i in range(y_true.shape[0]):
                valid_len = lengths[i]
                y_true_i = y_true[i, :valid_len]
                y_pred_i = y_pred[i, :valid_len]
                y_norm = torch.sum(y_true_i * y_pred_i) * y_true_i / (torch.sum(y_true_i ** 2) + 1e-8)
                sisnr = -2 * torch.log10(
                    torch.norm(y_norm) / torch.norm(y_pred_i - y_norm).clamp(self.eps) + self.eps
                )
                sisnr_list.append(sisnr)
            sisnr = torch.stack(sisnr_list).mean()
        else:
            y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (
                    torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)
            sisnr = -2 * torch.log10(
                torch.norm(y_norm, dim=-1, keepdim=True) /
                torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(self.eps) + self.eps
            ).mean()

        # 基础loss
        base_loss = self.lamda_ri * (real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr

        # 简化的PESQ loss计算
        try:
            # 确保输入维度正确 [batch, samples]
            if y_pred.dim() == 1:
                y_pred = y_pred.unsqueeze(0)
                y_true = y_true.unsqueeze(0)

            # 直接计算整个batch的PESQ loss
            pesq_loss_val = self.pesq_loss(y_true, y_pred).mean()

        except Exception as e:
            print(f"Warning: PESQ loss calculation failed: {e}")
            pesq_loss_val = torch.tensor(0.0, device=device, requires_grad=True)

        # 最终loss
        total_loss = base_loss + self.lamda_pesq * pesq_loss_val

        return total_loss


class HybridLoss_Mask_pesq_relu(nn.Module):
    def __init__(
            self,
            n_fft=512,
            hop_len=256,
            win_len=512,
            compress_factor=0.3,
            eps=1e-12,
            lamda_ri=30,
            lamda_mag=70,
            lamda_pesq=0.1,
            pesq_factor=0.5,
            relu_penalty_weight=1.0,  # 新增relu惩罚项
            p=0.3
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.window = torch.hann_window(win_len)
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag
        self.lamda_pesq = lamda_pesq
        self.relu_penalty_weight = relu_penalty_weight  # 新增relu惩罚项
        self.p = p

        # 使用PesqLoss
        self.pesq_loss = PesqLoss(
            factor=pesq_factor,
            sample_rate=16000,
            nbarks=49,
            win_length=512,
            n_fft=512,
            hop_length=256
        )

    def forward(self, y_pred, y_true, lengths=None):
        assert y_pred.shape == y_true.shape
        device = y_true.device

        if lengths is not None:
            max_len = y_true.shape[-1]
            mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
            mask = mask.float()
        else:
            mask = None

        # 原有的时域和频域loss计算
        if mask is not None:
            y_pred_masked = y_pred * mask
            y_true_masked = y_true * mask
        else:
            y_pred_masked = y_pred
            y_true_masked = y_true

        pred_stft = torch.stft(y_pred_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)
        true_stft = torch.stft(y_true_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)

        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        # 频域损失
        if mask is not None:
            stft_len = pred_stft.shape[-2]
            mask_stft = mask[..., :self.win_len + (stft_len - 1) * self.hop_len:self.hop_len]
            mask_stft = mask_stft.unsqueeze(-1)
        else:
            mask_stft = None

        if mask_stft is not None:
            real_loss = ((pred_stft_c.real - true_stft_c.real) ** 2 * mask_stft).sum() / mask_stft.sum()
            imag_loss = ((pred_stft_c.imag - true_stft_c.imag) ** 2 * mask_stft).sum() / mask_stft.sum()
            mag_loss = ((pred_mag ** self.c - true_mag ** self.c) ** 2 * mask_stft).sum() / mask_stft.sum()
        else:
            real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
            imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)
            mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # SI-SNR
        if mask is not None:
            sisnr_list = []
            for i in range(y_true.shape[0]):
                valid_len = lengths[i]
                y_true_i = y_true[i, :valid_len]
                y_pred_i = y_pred[i, :valid_len]
                y_norm = torch.sum(y_true_i * y_pred_i) * y_true_i / (torch.sum(y_true_i ** 2) + 1e-8)
                sisnr = -2 * torch.log10(
                    torch.norm(y_norm) / torch.norm(y_pred_i - y_norm).clamp(self.eps) + self.eps
                )
                sisnr_list.append(sisnr)
            sisnr = torch.stack(sisnr_list).mean()
        else:
            y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (
                    torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)
            sisnr = -2 * torch.log10(
                torch.norm(y_norm, dim=-1, keepdim=True) / torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(
                    self.eps) + self.eps
            ).mean()

        # 基础损失
        base_loss = self.lamda_ri * (real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr

        # PESQ 损失
        try:
            if y_pred.dim() == 1:
                y_pred = y_pred.unsqueeze(0)
                y_true = y_true.unsqueeze(0)
            pesq_loss_val = self.pesq_loss(y_true, y_pred).mean()
        except Exception as e:
            print(f"Warning: PESQ loss calculation failed: {e}")
            pesq_loss_val = torch.tensor(0.0, device=device, requires_grad=True)

        compressed_target = torch.pow(torch.abs(y_true) + 1e-10, self.p)
        compressed_estimated = torch.pow(torch.abs(y_pred) + 1e-10, self.p)
        excess = torch.relu(torch.abs(compressed_target) - torch.abs(compressed_estimated))
        # excess = torch.relu(torch.abs(y_true) - torch.abs(y_pred))
        if mask is not None:
            relu_penalty = (excess * mask).sum() / mask.sum()
        else:
            relu_penalty = excess.mean()

        # 最终损失
        total_loss = base_loss + self.lamda_pesq * pesq_loss_val + self.relu_penalty_weight * relu_penalty

        return total_loss


class HybridLoss_Mask_pesq_compressed(nn.Module):
    def __init__(
            self,
            n_fft=512,
            hop_len=256,
            win_len=512,
            compress_factor=0.3,
            eps=1e-12,
            lamda_ri=30,
            lamda_mag=70,
            lamda_pesq=0.1,
            pesq_factor=0.5,
            # relu_penalty_weight=5.0,  # 新增relu惩罚项
            p=0.3  # 幂律压缩参数
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.window = torch.hann_window(win_len)
        self.c = compress_factor
        self.eps = eps
        self.lamda_ri = lamda_ri
        self.lamda_mag = lamda_mag
        self.lamda_pesq = lamda_pesq
        # self.relu_penalty_weight = relu_penalty_weight  # 新增relu惩罚项
        self.p = p  # 幂律压缩参数

        # 使用PesqLoss
        self.pesq_loss = PesqLoss(
            factor=pesq_factor,
            sample_rate=16000,
            nbarks=49,
            win_length=512,
            n_fft=512,
            hop_length=256
        )

    def mc_mse_loss(self, target, estimated, p=0.3):
        """
        自定义幂律压缩均方误差损失函数
        """
        # 幅度压缩
        compressed_target = torch.pow(torch.abs(target) + 1e-10, p)
        compressed_estimated = torch.pow(torch.abs(estimated) + 1e-10, p)
        # 计算均方误差
        loss = torch.mean((compressed_estimated - compressed_target) ** 2)
        return loss

    def forward(self, y_pred, y_true, lengths=None):
        assert y_pred.shape == y_true.shape
        device = y_true.device

        if lengths is not None:
            max_len = y_true.shape[-1]
            mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
            mask = mask.float()
        else:
            mask = None

        # 原有的时域和频域loss计算
        if mask is not None:
            y_pred_masked = y_pred * mask
            y_true_masked = y_true * mask
        else:
            y_pred_masked = y_pred
            y_true_masked = y_true

        pred_stft = torch.stft(y_pred_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)
        true_stft = torch.stft(y_true_masked, self.n_fft, self.hop_len, self.win_len, self.window.to(device),
                               return_complex=True)

        pred_mag = torch.abs(pred_stft).clamp(self.eps)
        true_mag = torch.abs(true_stft).clamp(self.eps)

        pred_stft_c = pred_stft / pred_mag ** (1 - self.c)
        true_stft_c = true_stft / true_mag ** (1 - self.c)

        # 频域损失
        if mask is not None:
            stft_len = pred_stft.shape[-2]
            mask_stft = mask[..., :self.win_len + (stft_len - 1) * self.hop_len:self.hop_len]
            mask_stft = mask_stft.unsqueeze(-1)
        else:
            mask_stft = None

        if mask_stft is not None:
            real_loss = ((pred_stft_c.real - true_stft_c.real) ** 2 * mask_stft).sum() / mask_stft.sum()
            imag_loss = ((pred_stft_c.imag - true_stft_c.imag) ** 2 * mask_stft).sum() / mask_stft.sum()
            mag_loss = ((pred_mag ** self.c - true_mag ** self.c) ** 2 * mask_stft).sum() / mask_stft.sum()
        else:
            real_loss = torch.mean((pred_stft_c.real - true_stft_c.real) ** 2)
            imag_loss = torch.mean((pred_stft_c.imag - true_stft_c.imag) ** 2)
            mag_loss = torch.mean((pred_mag ** self.c - true_mag ** self.c) ** 2)

        # SI-SNR
        if mask is not None:
            sisnr_list = []
            for i in range(y_true.shape[0]):
                valid_len = lengths[i]
                y_true_i = y_true[i, :valid_len]
                y_pred_i = y_pred[i, :valid_len]
                y_norm = torch.sum(y_true_i * y_pred_i) * y_true_i / (torch.sum(y_true_i ** 2) + 1e-8)
                sisnr = -2 * torch.log10(
                    torch.norm(y_norm) / torch.norm(y_pred_i - y_norm).clamp(self.eps) + self.eps
                )
                sisnr_list.append(sisnr)
            sisnr = torch.stack(sisnr_list).mean()
        else:
            y_norm = torch.sum(y_true * y_pred, dim=-1, keepdim=True) * y_true / (
                    torch.sum(torch.square(y_true), dim=-1, keepdim=True) + 1e-8)
            sisnr = -2 * torch.log10(
                torch.norm(y_norm, dim=-1, keepdim=True) / torch.norm(y_pred - y_norm, dim=-1, keepdim=True).clamp(
                    self.eps) + self.eps
            ).mean()

        # 基础损失
        base_loss = self.lamda_ri * (real_loss + imag_loss) + self.lamda_mag * mag_loss + sisnr

        # PESQ 损失
        try:
            if y_pred.dim() == 1:
                y_pred = y_pred.unsqueeze(0)
                y_true = y_true.unsqueeze(0)
            pesq_loss_val = self.pesq_loss(y_true, y_pred).mean()
        except Exception as e:
            print(f"Warning: PESQ loss calculation failed: {e}")
            pesq_loss_val = torch.tensor(0.0, device=device, requires_grad=True)

        # ReLU 惩罚项，使用幂律压缩计算
        # excess = torch.relu(torch.abs(y_true) - torch.abs(y_pred))
        mse_loss = self.mc_mse_loss(y_true, y_pred, p=self.p)

        # 最终损失
        total_loss = base_loss + self.lamda_pesq * pesq_loss_val + mse_loss

        return total_loss


if __name__ == '__main__':
    a = torch.randn(2, 10000)
    b = torch.randn(2, 10000)

    loss_func = HybridLoss()
    loss = loss_func(a, b)
    print(loss)