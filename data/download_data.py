import argparse
from pathlib import Path
import shutil
import urllib.request
import zipfile


URLS = {
    "div2k_train_hr": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "div2k_val_hr": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}

# Jeux de test standards Set5 et Set14 (dépôt public SR benchmarks)
BENCHMARK_BASE = "https://raw.githubusercontent.com/jbhuang0604/SRCNN/master/Test/"
SET5_FILES = ["baby_GT.bmp", "bird_GT.bmp", "butterfly_GT.bmp", "head_GT.bmp", "woman_GT.bmp"]
SET14_FILES = [
    "baboon.bmp", "barbara.bmp", "bridge.bmp", "coastguard.bmp", "comic.bmp",
    "face.bmp", "flowers.bmp", "foreman.bmp", "lenna.bmp", "man.bmp",
    "monarch.bmp", "pepper.bmp", "ppt3.bmp", "zebra.bmp",
]


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"Déjà présent : {dst}")
        return
    print(f"Téléchargement : {url}")
    urllib.request.urlretrieve(url, dst)


def limit_images(src_dir: Path, dst_dir: Path, max_count: int) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    imgs = sorted([p for p in src_dir.iterdir() if p.suffix.lower() in exts])[:max_count]
    for p in imgs:
        target = dst_dir / p.name
        if not target.exists():
            shutil.copy2(p, target)
    print(f"{len(imgs)} images préparées dans {dst_dir}")


def prepare_set(name: str, filenames: list[str], out_root: Path) -> None:
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in filenames:
        dst = out_dir / fname
        if not dst.exists():
            try:
                urllib.request.urlretrieve(BENCHMARK_BASE + fname, dst)
            except Exception as exc:
                print(f"Avertissement ({fname}) : {exc}")
    print(f"{name} prêt dans {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prépare DIV2K réduit + Set5 + Set14")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--cache-dir", type=str, default="data/raw")
    parser.add_argument("--train-count", type=int, default=250)
    parser.add_argument("--val-count", type=int, default=50)
    parser.add_argument("--skip-div2k", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    cache_root = Path(args.cache_dir)

    if not args.skip_div2k:
        train_zip = cache_root / "DIV2K_train_HR.zip"
        val_zip = cache_root / "DIV2K_valid_HR.zip"
        train_extract = cache_root / "DIV2K_train_HR"
        val_extract = cache_root / "DIV2K_valid_HR"

        download_file(URLS["div2k_train_hr"], train_zip)
        if not train_extract.exists():
            with zipfile.ZipFile(train_zip, "r") as zf:
                zf.extractall(train_extract)
        # DIV2K extrait parfois un sous-dossier DIV2K_train_HR/DIV2K_train_HR
        nested_train = train_extract / "DIV2K_train_HR"
        limit_images(nested_train if nested_train.exists() else train_extract, out_root / "div2k_train_hr", args.train_count)

        download_file(URLS["div2k_val_hr"], val_zip)
        if not val_extract.exists():
            with zipfile.ZipFile(val_zip, "r") as zf:
                zf.extractall(val_extract)
        nested_val = val_extract / "DIV2K_valid_HR"
        limit_images(nested_val if nested_val.exists() else val_extract, out_root / "div2k_val_hr", args.val_count)

    prepare_set("set5_hr", SET5_FILES, out_root)
    prepare_set("set14_hr", SET14_FILES, out_root)


if __name__ == "__main__":
    main()