"""High-level Stage 1 preprocessing helpers."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Mapping, Optional, Sequence

from .tile_split import _publish_fov_products, tile_slide
from .channel_extract import (
    extract_channels_slide,
    print_channel_metadata,
    resolve_channel_names,
)
from ..segmentation.signal_prep import prepare_cellpose_inputs



def _get_raw_slides(base_dir: Path, slide_suffix: str) -> List[Path]:
    """Return raw slide paths under the experiment root."""
    base_dir = Path(base_dir)
    raw_slides = sorted(base_dir.glob(f"*{slide_suffix}"))
    if not raw_slides:
        raise FileNotFoundError(
            f"No raw slide files matching *{slide_suffix} were found in {base_dir}. "
            "Stage 1 expects whole-slide OME-TIFF files in the experiment root."
        )
    return raw_slides



def inspect_experiment_metadata(
    base_dir: Path,
    slide_suffix: str = ".ome.tif",
) -> Path:
    """
    Print channel metadata for the first raw slide in an experiment folder.

    Returns the Path of the slide that was inspected so notebooks can surface
    which file was used as the metadata reference.
    """
    raw_slides = _get_raw_slides(Path(base_dir), slide_suffix)
    reference_slide = raw_slides[0]

    print("==== Stage 1A | Inspect channel metadata on the first raw slide ====")
    print(f"Reference slide: {reference_slide.name}")
    print_channel_metadata(str(reference_slide))
    return reference_slide



def run_signal_preparation_pipeline(
    base_dir: Path,
    channel_names: Optional[List[str]],
    nuclear_markers: List[str],
    membrane_markers: List[str],
    slide_suffix: str = ".ome.tif",
    tile_size: int = 1024,
    overlap: int = 102,
    *,
    min_dapi_fraction: float = 0.01,
    dapi_channel_index: Optional[int] = None,
    normalize: bool = True,
    channel_mins_by_slide: Optional[Mapping[str, Sequence[float]]] = None,
) -> None:
    """
    Run the full Stage 1 preprocessing path from raw slide to Cellpose input.

    Run inspect_experiment_metadata() first in interactive workflows so the
    user can review the OME channel order before filling CHANNEL_NAMES.
    If the channel list is shorter than the raw image channel count, only the
    leading channels are exported and trailing channels are ignored.
    Keep a FOV when at least min_dapi_fraction of its in-slide pixels have
    DAPI above the slide's DAPI background (default fraction 0.01, background 0).
    Set dapi_channel_index to override DAPI identification from OME metadata.
    channel_mins_by_slide maps slide names without slide_suffix to backgrounds
    in source channel order, subtracted from every channel of each retained FOV.
    """
    base_dir = Path(base_dir)
    raw_slides = _get_raw_slides(base_dir, slide_suffix)
    reference_slide = raw_slides[0]

    resolved_channel_names = resolve_channel_names(
        slide_path=str(reference_slide),
        channel_names=channel_names,
    )
    print("==== Stage 1B | Channel names selected for extraction ====")
    for idx, name in enumerate(resolved_channel_names):
        print(f"  Channel {idx}: {name}")

    samples = {p.name.removesuffix(slide_suffix): p for p in raw_slides}
    if channel_mins_by_slide is not None and samples.keys() != channel_mins_by_slide.keys():
        raise ValueError("Channel minima must be supplied for exactly the input slides")

    for sample, source in samples.items():
        minima = None if channel_mins_by_slide is None else channel_mins_by_slide[sample]
        # Preserve the sample directory used by the original uncorrected tiler.
        slide_name = source.name.split(".")[0] if minima is None else sample
        with TemporaryDirectory(dir=base_dir, prefix=".prepare-fovs-") as work:
            staged_slide = Path(work) / slide_name
            coords = tile_slide(
                source, work, tile_size, overlap,
                min_dapi_fraction=min_dapi_fraction, dapi_channel_index=dapi_channel_index,
                channel_mins=minima, slide_name=slide_name,
            )
            if coords.empty:
                raise ValueError(f"{sample}: no FOVs passed min_dapi_fraction={min_dapi_fraction}")
            extract_channels_slide(staged_slide, resolved_channel_names)
            prepare_cellpose_inputs(staged_slide, nuclear_markers, membrane_markers, normalize=normalize)
            _publish_fov_products(staged_slide, base_dir / slide_name, (
                "Tiles", "image_data", "segmentation/cellpose_input", "fov_coordinates.csv",
            ))
