import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from cog import BaseModel, BaseRunner, Input, Path
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

WEIGHTS_DIR = "/weights"


class Output(BaseModel):
    embedding: list[float]
    dimension: int
    normalized: bool
    patch_tokens_shape: Optional[list[int]] = None
    patch_tokens_npy: Optional[Path] = None


class Runner(BaseRunner):
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(
            WEIGHTS_DIR, local_files_only=True
        )
        self.model = (
            AutoModel.from_pretrained(WEIGHTS_DIR, local_files_only=True)
            .to(self.device)
            .eval()
        )

    def run(
        self,
        image: Path = Input(description="Histology patch image (20x recommended)"),
        normalize_embedding: bool = Input(
            description="L2-normalize the 1024-dim [CLS] embedding", default=True
        ),
        return_patch_tokens: bool = Input(
            description="Also export spatial patch token embeddings as a .npy file",
            default=False,
        ),
    ) -> Output:
        pil_img = Image.open(str(image)).convert("RGB")
        inputs = self.processor(pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            cls_emb = outputs.last_hidden_state[:, 0, :]
            if normalize_embedding:
                cls_emb = F.normalize(cls_emb, p=2, dim=-1)
            emb_list = cls_emb.squeeze(0).float().cpu().tolist()

            patch_shape = None
            patch_path = None
            if return_patch_tokens:
                patches = outputs.last_hidden_state[:, 1:, :].squeeze(0).float().cpu().numpy()
                patch_shape = list(patches.shape)
                out_npy = "/tmp/patch_tokens.npy"
                np.save(out_npy, patches)
                patch_path = Path(out_npy)

        return Output(
            embedding=emb_list,
            dimension=len(emb_list),
            normalized=normalize_embedding,
            patch_tokens_shape=patch_shape,
            patch_tokens_npy=patch_path,
        )
