import os
from typing import Optional

import numpy as np
import tifffile
from cellpose import io, models
from cog import BaseModel, BaseRunner, Input, Path
from PIL import Image
from scipy.ndimage import binary_erosion

WEIGHTS_PATH = "/weights/cpsam_v2"


class Output(BaseModel):
    overlay_image: Path
    mask_tif: Path
    cell_count: int


def _to_display_rgb(img: np.ndarray) -> np.ndarray:
    """Convert arbitrary 2D/channel cellpose input array into uint8 RGB."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3:
        if arr.shape[0] <= 4 and arr.shape[2] > 4:
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] == 1:
            rgb = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] == 2:
            rgb = np.stack([arr[..., 0], arr[..., 1], np.zeros_like(arr[..., 0])], axis=-1)
        else:
            rgb = arr[..., :3]
    else:
        raise ValueError(f"Unsupported image shape for 2D segmentation: {arr.shape}")

    rgb = rgb.astype(np.float32)
    lo, hi = np.percentile(rgb, (1.0, 99.0))
    if hi > lo:
        rgb = (rgb - lo) / (hi - lo) * 255.0
    elif rgb.max() > 0:
        rgb = rgb / rgb.max() * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _render_overlay(img: np.ndarray, masks: np.ndarray) -> Image.Image:
    """Blend deterministic per-instance colors and white contours onto RGB image."""
    base = _to_display_rgb(img).astype(np.float32)
    fg = masks > 0
    if np.any(fg):
        max_id = int(masks.max())
        rng = np.random.default_rng(42)
        palette = np.zeros((max_id + 1, 3), dtype=np.float32)
        palette[1:] = rng.integers(50, 255, size=(max_id, 3), dtype=np.uint8).astype(np.float32)
        colored = palette[masks]
        base[fg] = 0.55 * base[fg] + 0.45 * colored[fg]

        eroded = binary_erosion(masks, structure=np.ones((3, 3), dtype=bool))
        boundaries = fg & ((masks != np.where(eroded, masks, 0)) | ~eroded)
        base[boundaries] = 255.0

    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


class Runner(BaseRunner):
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.model = models.CellposeModel(gpu=True, pretrained_model=WEIGHTS_PATH)

    def run(
        self,
        image: Path = Input(description="Input microscopy or histology image"),
        diameter: Optional[float] = Input(
            description="Expected cell diameter in pixels (leave empty for automatic)",
            default=None,
        ),
        flow_threshold: float = Input(
            description="Flow error threshold (higher = more masks, 0 disables filtering)",
            default=0.4,
            ge=0.0,
            le=3.0,
        ),
        cellprob_threshold: float = Input(
            description="Cell probability threshold (lower = larger/more masks)",
            default=0.0,
            ge=-6.0,
            le=6.0,
        ),
        min_size: int = Input(
            description="Minimum object area in pixels",
            default=15,
            ge=1,
        ),
        max_size_fraction: float = Input(
            description="Maximum object fraction of total image area",
            default=0.4,
            ge=0.01,
            le=1.0,
        ),
        normalize: bool = Input(description="Normalize image intensity", default=True),
        invert: bool = Input(description="Invert image intensity before segmentation", default=False),
        resample: bool = Input(description="Run dynamics at full image resolution", default=True),
        tile_overlap: float = Input(
            description="Fraction of overlap between tiles",
            default=0.1,
            ge=0.0,
            le=0.5,
        ),
        augment: bool = Input(description="Use test-time augmentation", default=False),
    ) -> Output:
        img = io.imread(str(image))
        img_in = (np.max(img) - img) if invert else img
        masks, _, _ = self.model.eval(
            img_in,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            min_size=min_size,
            max_size_fraction=max_size_fraction,
            normalize=normalize,
            resample=resample,
            tile_overlap=tile_overlap,
            augment=augment,
            bsize=256,
        )

        max_id = int(masks.max())
        mask_dtype = np.uint16 if max_id <= 65535 else np.uint32
        mask_out_path = "/tmp/masks.tif"
        tifffile.imwrite(mask_out_path, masks.astype(mask_dtype))

        overlay_out_path = "/tmp/overlay.png"
        _render_overlay(img, masks).save(overlay_out_path)

        return Output(
            overlay_image=Path(overlay_out_path),
            mask_tif=Path(mask_out_path),
            cell_count=max_id,
        )

