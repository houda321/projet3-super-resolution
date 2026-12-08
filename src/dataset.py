from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Dossier introuvable : {folder}")
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in VALID_EXTS])
    if not files:
        raise ValueError(f"Aucune image trouvée dans : {folder}")
    return files


class PatchSRDataset(Dataset):
    """Dataset d'entraînement/validation par extraction de patches HR à la volée."""

    def __init__(
        self,
        hr_dir: str | Path,
        scale: int = 4,
        patch_size: int = 128,
        patches_per_image: int = 16,
        max_images: int | None = None,
        augment: bool = True,
        seed: int = 42,
    ):
        assert scale in (2, 4), "scale doit être 2 ou 4"
        assert patch_size % scale == 0, "patch_size doit être divisible par scale"
        self.files = list_images(hr_dir)
        if max_images is not None:
            self.files = self.files[:max_images]

        self.scale = scale
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.files) * self.patches_per_image

    def _random_crop_hr(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        ps = self.patch_size
        if w < ps or h < ps:
            scale_up = max(ps / max(w, 1), ps / max(h, 1))
            img = img.resize((int(w * scale_up) + 1, int(h * scale_up) + 1), Image.Resampling.BICUBIC)
            w, h = img.size

        left = self.rng.randint(0, w - ps)
        top = self.rng.randint(0, h - ps)
        return img.crop((left, top, left + ps, top + ps))

    def _augment_hr(self, patch: Image.Image) -> Image.Image:
        if not self.augment:
            return patch
        if self.rng.random() < 0.5:
            patch = TF.hflip(patch)
        if self.rng.random() < 0.5:
            patch = TF.vflip(patch)
        k = self.rng.randint(0, 3)
        if k:
            patch = TF.rotate(patch, 90 * k)
        return patch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_idx = idx // self.patches_per_image
        with Image.open(self.files[img_idx]) as im:
            hr_img = im.convert("RGB")

        hr_patch = self._augment_hr(self._random_crop_hr(hr_img))
        lr_size = self.patch_size // self.scale
        lr_patch = hr_patch.resize((lr_size, lr_size), Image.Resampling.BICUBIC)

        hr_tensor = TF.to_tensor(hr_patch)  # [3, H, W] dans [0, 1]
        lr_tensor = TF.to_tensor(lr_patch)  # [3, H//s, W//s] dans [0, 1]
        return lr_tensor, hr_tensor


class EvalSRDataset(Dataset):
    """Dataset d'évaluation (Set5, Set14 ou validation complète)."""

    def __init__(self, hr_dir: str | Path, scale: int = 4, max_images: int | None = None):
        assert scale in (2, 4), "scale doit être 2 ou 4"
        self.files = list_images(hr_dir)
        if max_images is not None:
            self.files = self.files[:max_images]
        self.scale = scale

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        path = self.files[idx]
        with Image.open(path) as im:
            hr_img = im.convert("RGB")

        w, h = hr_img.size
        w_mod = (w // self.scale) * self.scale
        h_mod = (h // self.scale) * self.scale
        hr_img = hr_img.crop((0, 0, w_mod, h_mod))

        lr_img = hr_img.resize(
            (w_mod // self.scale, h_mod // self.scale),
            Image.Resampling.BICUBIC,
        )
        return TF.to_tensor(lr_img), TF.to_tensor(hr_img), path.name