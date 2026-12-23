"""Prepare external IIE inference modules and weights without changing site-packages."""
import hashlib
from vf_paths import resource_dir
from urllib.request import urlopen
from shutil import copyfileobj
from zipfile import ZipFile

ROOT = resource_dir("VF_IIE", "models/deepgaze_iie")
REV = "c7db17e2d1d7ea6468ffdee2cfaddf141095dcff"
RELEASE = "https://github.com/matthias-k/DeepGaze/releases/download/v1.0.0/"


def fetch(name, url, digest):
    path = ROOT / name
    source = path
    if not path.exists():
        source = path.with_suffix(".part")
        with urlopen(url, timeout=120) as response, source.open("wb") as out:
            copyfileobj(response, out)
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest().upper() != digest:
            raise ValueError(f"Unexpected checksum: {source}")
    if source != path:
        source.replace(path)
    return path


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    dg = fetch("dg-pinned.zip", "https://codeload.github.com/matthias-k/DeepGaze/zip/"+REV,
               "164854F2170CC5BCD4349E0DBA514D70CDD136E469829120C47DEEB62031E1FF")
    vision = fetch("vision06.zip", "https://codeload.github.com/pytorch/vision/zip/refs/tags/v0.6.0",
                   "FEA223EFBE3D6B76B0BBD0881C236BA788F01A49CD95171833EB02A9D03032C5")
    fetch("deepgaze2e.pth", RELEASE+"deepgaze2e.pth",
          "49B65724184F43A2B60426C29C12FD2B743B47AD9EB3435D3DD28E50EA4E2585")
    fetch("centerbias_mit1003.npy", RELEASE+"centerbias_mit1003.npy",
          "051645B7DA47884C138E81F28A4AFBADD99B6C3262EAF086434A9626E3578BE9")
    pkg = ROOT/"iie"/"deepgaze_pytorch"
    with ZipFile(dg) as z:
        for name in ["deepgaze2e", "modules", "layers", "features/normalizer",
                     "features/efficientnet_pytorch/__init__", "features/efficientnet_pytorch/model",
                     "features/efficientnet_pytorch/utils"]:
            path = pkg/(name+".py")
            path.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(f"DeepGaze-{REV}/deepgaze_pytorch/{name}.py")
            path.write_bytes(data.replace(b"import torchvision\n", b""))
    with ZipFile(vision) as z:
        for name in ["resnet", "densenet", "utils"]:
            (pkg/(name+".py")).write_bytes(z.read(f"vision-0.6.0/torchvision/models/{name}.py"))
    (pkg/"__init__.py").touch()


if __name__ == "__main__":
    main()
