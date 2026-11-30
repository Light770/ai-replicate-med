import json
import os
from collections import Counter

import cv2
import numpy as np
import torch
from cog import BaseModel, BaseRunner, Input, Path
from PIL import Image

from histoplus.helpers.constants import BIOPTIMUS_MEAN, BIOPTIMUS_STD, INFERENCE_TILE_SIZE
from histoplus.helpers.hub import (
    histoplus_cellvit_segmentor_20x,
    histoplus_cellvit_segmentor_40x,
)
from histoplus.helpers.segmentor.cellvit import CellViTSegmentor

WEIGHTS_DIR = "/weights"
TILE_SIZE = INFERENCE_TILE_SIZE  # 784
TILE_OVERLAP = 64

# Deterministic BGR colors per cell type for OpenCV drawing
CELL_COLORS_RGB = [
    (128, 128, 128),  # 0: Background
    (230, 25, 75),    # 1: Cancer cell
    (60, 180, 75),    # 2: Lymphocytes
    (0, 130, 200),    # 3: Fibroblasts
    (245, 130, 48),   # 4: Plasmocytes
    (145, 30, 180),   # 5: Eosinophils
    (70, 240, 240),   # 6: Neutrophils
    (240, 50, 230),   # 7: Macrophages
    (210, 245, 60),   # 8: Muscle Cell
    (250, 190, 212),  # 9: Endothelial Cell
    (0, 128, 128),    # 10: Red blood cell
    (220, 190, 255),  # 11: Epithelial
    (170, 110, 40),   # 12: Apoptotic Body
    (255, 250, 200),  # 13: Mitotic Figures
    (128, 0, 0),      # 14: Minor Stromal Cell
]


class Output(BaseModel):
    overlay_image: Path
    annotations_json: Path
    cell_count: int
    cell_type_counts: dict


def _tile_positions(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    positions = list(range(0, length - tile_size + 1, stride))
    if positions[-1] + tile_size < length:
        positions.append(length - tile_size)
    return positions


class Runner(BaseRunner):
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.segmentors = {
            "20x": CellViTSegmentor.from_weights_path(
                weights_path=os.path.join(WEIGHTS_DIR, "histoplus_cellvit_segmentor_20x.pt"),
                cell_type_mapping=histoplus_cellvit_segmentor_20x.class_mapping,
                mpp=0.5,
                segmentor_name=histoplus_cellvit_segmentor_20x.name,
                mean=BIOPTIMUS_MEAN,
                std=BIOPTIMUS_STD,
                mixed_precision=True,
                output_layers=[3, 5, 7, 11],
                train_image_size=224,
                inference_image_size=TILE_SIZE,
            ),
            "40x": CellViTSegmentor.from_weights_path(
                weights_path=os.path.join(WEIGHTS_DIR, "histoplus_cellvit_segmentor_40x.pt"),
                cell_type_mapping=histoplus_cellvit_segmentor_40x.class_mapping,
                mpp=0.25,
                segmentor_name=histoplus_cellvit_segmentor_40x.name,
                mean=BIOPTIMUS_MEAN,
                std=BIOPTIMUS_STD,
                mixed_precision=True,
                output_layers=[3, 5, 7, 11],
                train_image_size=448,
                inference_image_size=TILE_SIZE,
            ),
        }
        self.class_to_color = {
            name: CELL_COLORS_RGB[idx % len(CELL_COLORS_RGB)]
            for idx, name in histoplus_cellvit_segmentor_20x.class_mapping.items()
        }

    def run(
        self,
        image: Path = Input(description="H&E histology image (.png, .jpg, .tif)"),
        magnification: str = Input(
            description="Objective magnification of the input image",
            choices=["20x", "40x"],
            default="20x",
        ),
        min_confidence: float = Input(
            description="Minimum cell type probability to include",
            default=0.0,
            ge=0.0,
            le=1.0,
        ),
    ) -> Output:
        segmentor = self.segmentors[magnification]
        postprocess_fn = segmentor.get_postprocess_fn()

        pil_img = Image.open(str(image)).convert("RGB")
        rgb_np = np.asarray(pil_img)
        h, w = rgb_np.shape[:2]

        xs = _tile_positions(w, TILE_SIZE, TILE_OVERLAP)
        ys = _tile_positions(h, TILE_SIZE, TILE_OVERLAP)
        margin = TILE_OVERLAP // 2

        cells: list[dict] = []
        for iy, y0 in enumerate(ys):
            for ix, x0 in enumerate(xs):
                x1 = min(x0 + TILE_SIZE, w)
                y1 = min(y0 + TILE_SIZE, h)
                crop = rgb_np[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                if ch < TILE_SIZE or cw < TILE_SIZE:
                    crop = cv2.copyMakeBorder(
                        crop,
                        0,
                        TILE_SIZE - ch,
                        0,
                        TILE_SIZE - cw,
                        cv2.BORDER_REFLECT_101,
                    )

                tensor = segmentor.transform(Image.fromarray(crop)).unsqueeze(0).to(self.device)
                with torch.inference_mode():
                    raw_out = segmentor.forward(tensor)
                    np_out = {k: v.detach().cpu().numpy() for k, v in raw_out.items()}

                tile_preds = postprocess_fn(np_out)
                if not tile_preds:
                    continue
                pred = tile_preds[0]

                x_min_keep = 0 if ix == 0 else margin
                x_max_keep = cw if ix == len(xs) - 1 else TILE_SIZE - margin
                y_min_keep = 0 if iy == 0 else margin
                y_max_keep = ch if iy == len(ys) - 1 else TILE_SIZE - margin

                for contour, bbox, centroid, ctype, prob in zip(
                    pred.contours,
                    pred.bounding_boxes,
                    pred.centroids,
                    pred.cell_types,
                    pred.cell_type_probabilities,
                ):
                    if float(prob) < min_confidence:
                        continue
                    cx_local, cy_local = float(centroid[0]), float(centroid[1])
                    if not (x_min_keep <= cx_local < x_max_keep and y_min_keep <= cy_local < y_max_keep):
                        continue
                    cx, cy = cx_local + x0, cy_local + y0
                    if cx >= w or cy >= h:
                        continue

                    pts = np.asarray(contour, dtype=np.float32)
                    pts[:, 0] = np.clip(pts[:, 0] + x0, 0, w - 1)
                    pts[:, 1] = np.clip(pts[:, 1] + y0, 0, h - 1)

                    bx0 = float(np.clip(bbox[0] + x0, 0, w - 1))
                    by0 = float(np.clip(bbox[1] + y0, 0, h - 1))
                    bx1 = float(np.clip(bbox[2] + x0, 0, w - 1))
                    by1 = float(np.clip(bbox[3] + y0, 0, h - 1))

                    cells.append(
                        {
                            "cell_type": ctype,
                            "probability": round(float(prob), 4),
                            "centroid": [round(cx, 2), round(cy, 2)],
                            "bbox": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                            "contour": np.round(pts, 1).tolist(),
                        }
                    )

        overlay_bgr = cv2.cvtColor(rgb_np.copy(), cv2.COLOR_RGB2BGR)
        counts: Counter[str] = Counter()
        for cell in cells:
            ctype = cell["cell_type"]
            counts[ctype] += 1
            r, g, b = self.class_to_color.get(ctype, (255, 255, 255))
            pts_i32 = np.asarray(cell["contour"], dtype=np.int32).reshape((-1, 1, 2))
            if len(pts_i32) >= 3:
                cv2.polylines(overlay_bgr, [pts_i32], isClosed=True, color=(b, g, r), thickness=2)

        overlay_out = "/tmp/overlay.png"
        cv2.imwrite(overlay_out, overlay_bgr)

        json_out = "/tmp/annotations.json"
        payload = {
            "magnification": magnification,
            "image_size": {"width": w, "height": h},
            "cell_count": len(cells),
            "cell_type_counts": dict(counts),
            "cells": cells,
        }
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        return Output(
            overlay_image=Path(overlay_out),
            annotations_json=Path(json_out),
            cell_count=len(cells),
            cell_type_counts=dict(counts),
        )
