"""Export the deck to slides.pdf: one headless-Chrome screenshot per slide (static 3D stills), joined with Pillow.

  python slides/export_pdf.py [--chrome PATH] [--keep DIR]
"""
import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--keep", help="directory to keep the PNG of every slide")
    a = ap.parse_args()
    n = len(re.findall(r"^<section", (HERE / "index.html").read_text(encoding="utf-8"), flags=re.M))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(a.keep) if a.keep else Path(tmp)
        out.mkdir(parents=True, exist_ok=True)
        pages = []
        for k in range(n):
            png = out / f"slide_{k + 1:02d}.png"
            subprocess.run([a.chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            f"--user-data-dir={tmp}/profile", "--window-size=1280,720", "--force-device-scale-factor=2",
                            "--virtual-time-budget=4000", f"--screenshot={png}",
                            f"{(HERE / 'index.html').as_uri()}?static#/{k}"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            pages.append(Image.open(png).convert("RGB"))
        pages[0].save(HERE / "slides.pdf", save_all=True, append_images=pages[1:], resolution=144.0)
    print("wrote", HERE / "slides.pdf", n, "slides")


if __name__ == "__main__":
    main()
