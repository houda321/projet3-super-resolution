import argparse
from pathlib import Path
import sys

import gradio as gr
import torch
import torchvision.transforms.functional as TF
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models import bicubic_upsample, SimpleSRCNN, LightGenerator, LightSRDiffusion


def load_models(ckpt_dir: Path, scale: int, device: str):
    cnn = SimpleSRCNN(scale=scale, num_features=64, num_blocks=4).to(device)
    gen = LightGenerator(scale=scale, num_features=64, num_blocks=6).to(device)
    diff = LightSRDiffusion(scale=scale, channels=64, num_steps=50).to(device)

    cnn_path = ckpt_dir / "cnn_leger_x4.pth"
    gan_path = ckpt_dir / "gan_leger_x4.pth"
    dif_path = ckpt_dir / "diffusion_legere_x4.pth"

    if cnn_path.exists():
        cnn.load_state_dict(torch.load(cnn_path, map_location=device))
    if gan_path.exists():
        gen.load_state_dict(torch.load(gan_path, map_location=device))
    if dif_path.exists():
        diff.load_state_dict(torch.load(dif_path, map_location=device))

    cnn.eval()
    gen.eval()
    diff.eval()
    return cnn, gen, diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn, gen, diff = load_models(Path(args.ckpt_dir), args.scale, device)

    def predict(pil_img, method_name, zoom_factor):
        if pil_img is None:
            return None
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        max_side = 160
        if max(w, h) > max_side:
            ratio = max_side / max(w, h)
            rgb = rgb.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.Resampling.BICUBIC)

        lr_t = TF.to_tensor(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            if method_name == "Bicubique":
                sr_t = bicubic_upsample(lr_t, args.scale)[0]
            elif method_name == "CNN léger":
                sr_t = cnn(lr_t)[0]
            elif method_name == "GAN léger":
                sr_t = gen(lr_t)[0]
            else:
                sr_t = diff.sample(lr_t, sample_steps=args.steps)[0]

        out = TF.to_pil_image(sr_t.clamp(0.0, 1.0).cpu())
        if zoom_factor > 1:
            sw, sh = out.size
            zw, zh = max(16, sw // zoom_factor), max(16, sh // zoom_factor)
            left, top = (sw - zw) // 2, (sh - zh) // 2
            out = out.crop((left, top, left + zw, top + zh)).resize((sw, sh), Image.Resampling.NEAREST)
        return out

    interface = gr.Interface(
        fn=predict,
        inputs=[
            gr.Image(type="pil", label="Image d'entrée (LR)"),
            gr.Radio(["Bicubique", "CNN léger", "GAN léger", "Diffusion légère"], value="GAN léger", label="Méthode"),
            gr.Slider(minimum=1, maximum=4, step=1, value=2, label="Zoom"),
        ],
        outputs=gr.Image(type="pil", label="Image agrandie (SR)"),
        title="Projet 3 — Super-résolution à faible coût (×4)",
    )
    interface.launch(share=args.share)


if __name__ == "__main__":
    main()