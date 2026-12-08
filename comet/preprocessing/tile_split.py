"""
tile_split.py - COMET preprocessing step 1
Splits a whole-slide mIHC image (qptiff/ome.tiff) into overlapping tiles
and records each tile's coordinates in fov_coordinates.csv.
"""

import re
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import tifffile

from .channel_extract import get_channel_names_from_metadata



def _squeeze_to_chw(img: np.ndarray, path: str = "") -> np.ndarray:
    """
    Normalise tifffile output to (C, H, W).

    tifffile can return ome.tiff as (C, H, W), (H, W, C), (C, Z, H, W),
    or (T, C, H, W) depending on metadata. This function always returns
    (C, H, W) for consistent downstream processing.
    """
    if img.ndim == 2:
        return img[np.newaxis, :, :]
    if img.ndim == 3:
        # (H, W, C) if channel count is last and smaller than both spatial dims
        if img.shape[-1] < img.shape[0] and img.shape[-1] < img.shape[1]:
            return np.transpose(img, (2, 0, 1))
        return img  # already (C, H, W)
    if img.ndim == 4:
        # (C, Z, H, W) or (T, C, H, W): take the first Z-plane or timepoint
        img = img[:, 0, :, :]
        return img
    raise ValueError(
        f"Cannot normalise array with ndim={img.ndim}, shape={img.shape}. "
        f"File: {path}"
    )


def _publish_fov_products(staged_slide: Path, slide_dir: Path, products: Sequence[str]) -> None:
    """Replace Stage 1 products together so a rerun cannot retain obsolete FOVs."""
    previous = staged_slide.parent / ".previous"
    moved, installed = [], []
    try:
        for name in products:
            destination = slide_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                backup = previous / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                destination.rename(backup)
                moved.append(name)
            (staged_slide / name).rename(destination)
            installed.append(name)
    except BaseException:
        for name in reversed(installed):
            (slide_dir / name).rename(staged_slide / name)
        for name in reversed(moved):
            (previous / name).rename(slide_dir / name)
        raise


def _dapi_index(slide_path: Path, channels: int, index: Optional[int]) -> int:
    if index is not None:
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < channels:
            raise ValueError(f"{slide_path.name}: dapi_channel_index must be an integer in [0, {channels})")
        return int(index)
    if channels == 1:
        return 0
    names = get_channel_names_from_metadata(str(slide_path)) or []
    matches = [
        i for i, name in enumerate(names[:channels])
        if re.search(r"\bDAPI\b", name or "", re.IGNORECASE)
    ]
    if len(matches) != 1:
        raise ValueError(f"{slide_path.name}: cannot identify a unique DAPI channel; set dapi_channel_index")
    return matches[0]


def tile_slide(
    slide_path: str,
    output_dir: str,
    tile_size: int = 1024,
    overlap: int = 102,
    *,
    min_dapi_fraction: float = 0.01,
    dapi_channel_index: Optional[int] = None,
    channel_mins: Optional[Sequence[float]] = None,
    slide_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Tile a whole-slide image into overlapping FOVs.

    Parameters
    ----------
    slide_path : str
        Path to the input qptiff / ome.tiff slide.
    output_dir : str
        Directory under which <slide_name>/Tiles/ will be created.
    tile_size : int
        Width and height of each tile in pixels (default 1024).
    overlap : int
        Overlap in pixels between adjacent tiles (default 102, ~10% of 1024).
    min_dapi_fraction : float
        Minimum fraction of in-slide pixels with raw DAPI strictly above its
        background (default 0.01). Zero keeps every window.
    dapi_channel_index : int, optional
        Zero-based source channel. By default use the unique OME DAPI label,
        or channel zero for single-channel images.
    channel_mins : sequence of float, optional
        Backgrounds in source channel order. Defaults to zero background.
    slide_name : str, optional
        Name of the sample output directory.

    Returns
    -------
    pd.DataFrame
        Table with columns [FOV_Name, X, Y, Width, Height].
    """
    slide_path = Path(slide_path)
    slide_name = slide_name or slide_path.name.split(".")[0]

    if not isinstance(min_dapi_fraction, Real) or not 0 <= min_dapi_fraction <= 1:
        raise ValueError("min_dapi_fraction must be a finite number between 0 and 1")
    slide_dir = Path(output_dir) / slide_name

    print(f"Loading {slide_path} ...")
    img = tifffile.imread(str(slide_path))

    img = _squeeze_to_chw(img, str(slide_path))
    C, H, W = img.shape
    print(f"  Image shape: {img.shape}, dtype: {img.dtype}")
    index = None
    if min_dapi_fraction > 0 or dapi_channel_index is not None:
        index = _dapi_index(slide_path, C, dapi_channel_index)
    offsets = None
    if channel_mins is not None:
        offsets = np.asarray(channel_mins, dtype=np.float32)
        if offsets.shape != (C,) or not np.isfinite(offsets).all() or (offsets < 0).any():
            raise ValueError(f"{slide_path.name}: expected {C} finite, nonnegative channel minima")
    dapi_background = offsets[index] if offsets is not None and index is not None else 0.0

    step = tile_size - overlap
    coordinates = []

    slide_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=slide_dir, prefix=".tiles-") as work:
        staged_slide = Path(work) / "slide"
        tile_out_dir = staged_slide / "Tiles"
        tile_out_dir.mkdir(parents=True)
        for y in range(0, H, step):
            for x in range(0, W, step):
                y_end = min(y + tile_size, H)
                x_end = min(x + tile_size, W)
                patch = img[:, y:y_end, x:x_end]
                if min_dapi_fraction > 0:
                    dapi = patch[index]
                    fraction = np.count_nonzero(dapi > dapi_background) / dapi.size
                    if fraction < min_dapi_fraction:
                        continue
                if offsets is not None:
                    # Overlapping windows share source pixels. Correct a separate FOV buffer.
                    patch = np.subtract(patch, offsets[:, None, None], dtype=np.float32, order="C")
                    np.maximum(patch, 0, out=patch)

                # Pad edges to full tile_size
                if patch.shape[1] < tile_size or patch.shape[2] < tile_size:
                    pad_y = tile_size - patch.shape[1]
                    pad_x = tile_size - patch.shape[2]
                    patch = np.pad(patch, ((0, 0), (0, pad_y), (0, pad_x)),
                                   mode="constant", constant_values=0)

                fov_name = f"FOV{len(coordinates)}"
                tifffile.imwrite(
                    str(tile_out_dir / f"{fov_name}.tif"),
                    patch,
                    photometric="minisblack",
                )

                coordinates.append({
                    "FOV_Name": fov_name,
                    "X": x,
                    "Y": y,
                    "Width": tile_size,
                    "Height": tile_size,
                })
        coords_df = pd.DataFrame(coordinates, columns=["FOV_Name", "X", "Y", "Width", "Height"])
        coords_df.to_csv(staged_slide / "fov_coordinates.csv", index=False)
        _publish_fov_products(staged_slide, slide_dir, ("Tiles", "fov_coordinates.csv"))
    print(f"[tile_slide] {slide_name}: {len(coords_df)} FOVs with min_dapi_fraction={min_dapi_fraction:g}")
    return coords_df


def tile_experiment(
    experiment_dir: str,
    suffix: str = ".ome.tif",
    tile_size: int = 1024,
    overlap: int = 102,
    *,
    min_dapi_fraction: float = 0.01,
    dapi_channel_index: Optional[int] = None,
) -> None:
    """
    Tile all slides in an experiment folder.

    Parameters
    ----------
    experiment_dir : str
        Root folder containing slide files.
    suffix : str
        File extension to glob for (e.g. '.ome.tif', '.tiff').
    tile_size, overlap, min_dapi_fraction, dapi_channel_index : see tile_slide().
    """
    experiment_dir = Path(experiment_dir)
    slides = sorted(experiment_dir.glob(f"*{suffix}"))

    if not slides:
        raise FileNotFoundError(
            f"No slides with suffix '{suffix}' found in {experiment_dir}"
        )

    for slide in slides:
        tile_slide(
            slide_path=str(slide),
            output_dir=str(experiment_dir),
            tile_size=tile_size,
            overlap=overlap,
            min_dapi_fraction=min_dapi_fraction,
            dapi_channel_index=dapi_channel_index,
        )
