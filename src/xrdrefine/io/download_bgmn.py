import os
import platform
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm


def download_bgmn():
    os_name = platform.system()

    if os_name not in ["Darwin", "Linux", "Windows"]:
        raise RuntimeError(f"Unsupported OS: {os_name}")

    URL = f"https://cedergrouphub.github.io/dara/_static/bgmnwin_{os_name}.zip"

    r = requests.get(URL, stream=True, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"Failed to download BGMN: {r.status_code} {r.reason}")

    bgmn_folder = Path(__file__).parent.parent / "bgmn"
    bgmn_folder.mkdir(parents=True, exist_ok=True)

    total_size = int(r.headers.get("content-length", 0))
    block_size = 1024
    t = tqdm(total=total_size, unit="B", unit_scale=True)
    with (bgmn_folder / "bgmnwin.zip").open("wb") as f:
        for data in r.iter_content(block_size):
            t.update(len(data))
            f.write(data)
    t.close()

    with zipfile.ZipFile(bgmn_folder / "bgmnwin.zip", "r") as zip_ref:
        zip_ref.extractall(bgmn_folder)

    os.remove(bgmn_folder / "bgmnwin.zip")

if __name__ == "__main__":
    download_bgmn()
