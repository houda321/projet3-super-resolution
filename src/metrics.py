import time
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips


class SRMetricsEvaluator:
    def __init__(self, device: str | None = None, lpips_net: str = "alex"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lpips_fn = lpips.LPIPS(net=lpips_net).to(self.device).eval()

    @staticmethod
    def _to_numpy_hwc(tensor_chw: torch.Tensor) -> np.ndarray:
        arr = tensor_chw.detach().clamp(0.0, 1.0).cpu().numpy()
        return np.transpose(arr, (1, 2, 0))

    def compute_image_metrics(self, pred_chw: torch.Tensor, hr_chw: torch.Tensor) -> dict[str, float]:
        pred_np = self._to_numpy_hwc(pred_chw)
        hr_np = self._to_numpy_hwc(hr_chw)

        psnr = float(peak_signal_noise_ratio(hr_np, pred_np, data_range=1.0))
        ssim = float(structural_similarity(hr_np, pred_np, channel_axis=-1, data_range=1.0))

        with torch.no_grad():
            p = pred_chw.unsqueeze(0).to(self.device) * 2.0 - 1.0
            t = hr_chw.unsqueeze(0).to(self.device) * 2.0 - 1.0
            lpips_val = float(self.lpips_fn(p, t).item())

        return {"psnr": psnr, "ssim": ssim, "lpips": lpips_val}

    def benchmark_model(self, model_fn, dataloader, warmup: int = 3) -> dict[str, float]:
        """
        model_fn(lr_batch) -> sr_batch (tenseurs dans [0, 1])
        Mesure PSNR, SSIM, LPIPS, latence moyenne (ms/image) et pic VRAM (Mo).
        """
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        psnr_list, ssim_list, lpips_list, times_ms = [], [], [], []
        seen_images = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                lr = batch[0].to(self.device)
                hr = batch[1].to(self.device)

                if self.device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                sr = model_fn(lr).clamp(0.0, 1.0)
                if self.device == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0

                if batch_idx >= warmup:
                    per_img_ms = dt_ms / max(lr.size(0), 1)
                    times_ms.extend([per_img_ms] * lr.size(0))

                for i in range(lr.size(0)):
                    m = self.compute_image_metrics(sr[i], hr[i])
                    psnr_list.append(m["psnr"])
                    ssim_list.append(m["ssim"])
                    lpips_list.append(m["lpips"])
                    seen_images += 1

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2))
            if self.device == "cuda"
            else 0.0
        )
        mean_ms = float(np.mean(times_ms)) if times_ms else 0.0

        return {
            "num_images": seen_images,
            "psnr_mean": float(np.mean(psnr_list)),
            "ssim_mean": float(np.mean(ssim_list)),
            "lpips_mean": float(np.mean(lpips_list)),
            "ms_per_image": mean_ms,
            "fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
            "peak_vram_mb": peak_vram_mb,
        }