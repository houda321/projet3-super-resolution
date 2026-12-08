import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def bicubic_upsample(lr: torch.Tensor, scale: int) -> torch.Tensor:
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0.0, 1.0)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SimpleSRCNN(nn.Module):
    """Réseau simple léger avec upsampling par PixelShuffle (x2 ou x4)."""

    def __init__(self, scale: int = 4, num_features: int = 64, num_blocks: int = 4):
        super().__init__()
        assert scale in (2, 4)
        self.head = nn.Sequential(
            nn.Conv2d(3, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResidualBlock(num_features) for _ in range(num_blocks)])

        up_layers = []
        steps = 1 if scale == 2 else 2
        for _ in range(steps):
            up_layers.extend([
                nn.Conv2d(num_features, num_features * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                nn.ReLU(inplace=True),
            ])
        up_layers.append(nn.Conv2d(num_features, 3, kernel_size=3, padding=1))
        self.upsample = nn.Sequential(*up_layers)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        base = bicubic_upsample(lr, scale=4 if len(self.upsample) > 5 else 2)
        feat = self.head(lr)
        feat = self.body(feat) + feat
        out = self.upsample(feat) + base
        return out.clamp(0.0, 1.0)


class LightGenerator(nn.Module):
    """Générateur léger type SRGAN compact."""

    def __init__(self, scale: int = 4, num_features: int = 64, num_blocks: int = 6):
        super().__init__()
        assert scale in (2, 4)
        self.scale = scale
        self.entry = nn.Sequential(
            nn.Conv2d(3, num_features, kernel_size=3, padding=1),
            nn.PReLU(),
        )
        self.res_blocks = nn.Sequential(*[ResidualBlock(num_features) for _ in range(num_blocks)])
        self.mid_conv = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)

        up = []
        steps = 1 if scale == 2 else 2
        for _ in range(steps):
            up.extend([
                nn.Conv2d(num_features, num_features * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                nn.PReLU(),
            ])
        up.append(nn.Conv2d(num_features, 3, kernel_size=3, padding=1))
        self.upsample = nn.Sequential(*up)

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        x0 = self.entry(lr)
        x = self.mid_conv(self.res_blocks(x0)) + x0
        return self.upsample(x).clamp(0.0, 1.0)


class PatchDiscriminator(nn.Module):
    """Discriminateur léger pour l'entraînement GAN."""

    def __init__(self, base_ch: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base_ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(base_ch * 4, 1),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.net(img).squeeze(-1)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class LightSRDiffusion(nn.Module):
    """
    Diffusion légère conditionnée par l'image LR upsamplée (bicubic).
    Prédit le bruit ajouté sur la cible HR dans [-1, 1], avec échantillonnage rapide.
    """

    def __init__(self, scale: int = 4, channels: int = 64, num_steps: int = 50):
        super().__init__()
        assert scale in (2, 4)
        self.scale = scale
        self.num_steps = num_steps

        betas = torch.linspace(1e-4, 2e-2, num_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(channels),
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        # Entrée : x_t (3 canaux) + lr_up (3 canaux) = 6 canaux
        self.in_conv = nn.Conv2d(6, channels, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(4)])
        self.out_conv = nn.Conv2d(channels, 3, kernel_size=3, padding=1)

    def predict_noise(self, x_t: torch.Tensor, lr_up: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.in_conv(torch.cat([x_t, lr_up], dim=1)) + t_emb)
        h = self.body(h)
        return self.out_conv(h)

    def training_loss(self, lr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        b = hr.size(0)
        device = hr.device
        t = torch.randint(0, self.num_steps, (b,), device=device)
        hr_scaled = hr * 2.0 - 1.0
        lr_up = bicubic_upsample(lr, self.scale) * 2.0 - 1.0

        noise = torch.randn_like(hr_scaled)
        a_bar = self.sqrt_alphas_cumprod[t].view(b, 1, 1, 1)
        one_minus_a_bar = self.sqrt_one_minus_alphas_cumprod[t].view(b, 1, 1, 1)
        x_t = a_bar * hr_scaled + one_minus_a_bar * noise

        pred_noise = self.predict_noise(x_t, lr_up, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, lr: torch.Tensor, sample_steps: int = 15) -> torch.Tensor:
        device = lr.device
        b = lr.size(0)
        lr_up = bicubic_upsample(lr, self.scale) * 2.0 - 1.0
        x = torch.randn_like(lr_up)

        step_indices = torch.linspace(self.num_steps - 1, 0, steps=min(sample_steps, self.num_steps)).long()
        for idx_pos, step in enumerate(step_indices):
            t = torch.full((b,), int(step.item()), device=device, dtype=torch.long)
            eps = self.predict_noise(x, lr_up, t)

            alpha_bar_t = self.alphas_cumprod[t].view(b, 1, 1, 1)
            x0_pred = ((x - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)).clamp(-1.0, 1.0)

            if idx_pos < len(step_indices) - 1:
                next_step = int(step_indices[idx_pos + 1].item())
                alpha_bar_next = self.alphas_cumprod[next_step]
                x = torch.sqrt(alpha_bar_next) * x0_pred + torch.sqrt(1.0 - alpha_bar_next) * eps
            else:
                x = x0_pred

        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)