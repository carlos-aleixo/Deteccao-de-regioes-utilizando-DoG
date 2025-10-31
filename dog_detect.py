#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage import io, img_as_float
from skimage.color import rgb2gray
from skimage.feature import blob_dog
from skimage.exposure import equalize_adapthist
from skimage.restoration import denoise_bilateral

def preprocess_to_gray(img):
    gray = rgb2gray(img) if img.ndim == 3 else img
    den = denoise_bilateral(gray, sigma_color=0.05, sigma_spatial=5, channel_axis=None)
    return equalize_adapthist(den, clip_limit=0.02)

def detect_blobs_dog(gray, min_sigma=1.5, max_sigma=30.0, sigma_ratio=1.6, threshold=0.06, overlap=0.5):
    return blob_dog(gray, min_sigma=min_sigma, max_sigma=max_sigma, sigma_ratio=sigma_ratio, threshold=threshold, overlap=overlap)

def blobs_to_dataframe(blobs, pixel_size_mm=None):
    if blobs.size == 0:
        return pd.DataFrame(columns=["y_px", "x_px", "sigma", "radius_px", "area_px", "radius_mm", "area_mm2"])
    radii = blobs[:, 2] * math.sqrt(2)
    areas = math.pi * radii**2
    df = pd.DataFrame({"y_px": blobs[:, 0], "x_px": blobs[:, 1], "sigma": blobs[:, 2], "radius_px": radii, "area_px": areas})
    if pixel_size_mm and pixel_size_mm > 0:
        df["radius_mm"] = df["radius_px"] * pixel_size_mm
        df["area_mm2"] = df["area_px"] * (pixel_size_mm ** 2)
    else:
        df["radius_mm"] = np.nan
        df["area_mm2"] = np.nan
    return df

def plot_overlays(img, gray, blobs, title=""):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img if img.ndim == 3 else gray, cmap=None if img.ndim == 3 else "gray")
    for y, x, s in blobs:
        r = s * math.sqrt(2)
        ax.add_patch(plt.Circle((x, y), r, fill=False, linewidth=1.5))
    ax.set_title(title)
    ax.set_axis_off()
    plt.tight_layout()
    plt.show()
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Detecção de regiões (blobs) com DoG em imagem local.")
    parser.add_argument("image", nargs="?", help="Caminho da imagem (jpg/png/tif...)")
    parser.add_argument("--min-sigma", type=float, default=1.5)
    parser.add_argument("--max-sigma", type=float, default=30.0)
    parser.add_argument("--sigma-ratio", type=float, default=1.6)
    parser.add_argument("--threshold", type=float, default=0.06)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--pixel-size-mm", type=float, default=None)
    args = parser.parse_args()

    image_path = Path(args.image or input("Informe o caminho da imagem: ").strip())
    if not image_path.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")

    img = img_as_float(io.imread(str(image_path)))
    gray = preprocess_to_gray(img)
    blobs = detect_blobs_dog(gray, args.min_sigma, args.max_sigma, args.sigma_ratio, args.threshold, args.overlap)
    df = blobs_to_dataframe(blobs, args.pixel_size_mm)
    h, w = gray.shape
    coverage_pct = float(df["area_px"].sum() / (h * w) * 100.0) if len(df) else 0.0

    print(f"Blobs detectados: {len(df)}")
    print(f"Cobertura estimada: {coverage_pct:.2f}% dos pixels")
    if len(df):
        print(df.head().to_string(index=False))

    plot_overlays(img, gray, blobs, f"DoG — {len(df)} regiões (cov {coverage_pct:.2f}%)")

if __name__ == "__main__":
    main()