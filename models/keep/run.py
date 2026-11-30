import json
import os
from typing import Optional

import torch
from cog import BaseRunner, Input, Path
from PIL import Image
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

WEIGHTS_DIR = "/weights"


def _parse_texts(raw: str) -> list[str]:
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    return [line.strip() for line in text.splitlines() if line.strip()]


class Runner(BaseRunner):
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = (
            AutoModel.from_pretrained(
                WEIGHTS_DIR, trust_remote_code=True, local_files_only=True
            )
            .to(self.device)
            .eval()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            WEIGHTS_DIR, trust_remote_code=True, local_files_only=True
        )
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    size=224, interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.CenterCrop(size=(224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def run(
        self,
        image: Optional[Path] = Input(
            description="Histology image patch (optional if only encoding text)",
            default=None,
        ),
        texts: str = Input(
            description="Candidate pathology descriptions (newline-separated or JSON list)",
            default="",
        ),
        return_embeddings: bool = Input(
            description="Include 768-dim normalized image/text embeddings in output",
            default=True,
        ),
    ) -> dict:
        text_list = _parse_texts(texts)
        if image is None and not text_list:
            raise ValueError("Provide at least one of 'image' or 'texts'.")

        result: dict = {}
        img_feat = None
        txt_feat = None

        with torch.inference_mode():
            if image is not None:
                pil_img = Image.open(str(image)).convert("RGB")
                img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
                img_feat = self.model.encode_image(img_tensor)
                if return_embeddings:
                    result["image_embedding"] = img_feat.squeeze(0).float().cpu().tolist()

            if text_list:
                token_inputs = self.tokenizer(
                    text_list,
                    max_length=256,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                token_inputs = {k: v.to(self.device) for k, v in token_inputs.items()}
                txt_feat = self.model.encode_text(token_inputs)
                if return_embeddings:
                    result["text_embeddings"] = txt_feat.float().cpu().tolist()

            if img_feat is not None and txt_feat is not None:
                cos_sim = (img_feat @ txt_feat.T).squeeze(0)
                logits = self.model.logit_scale.exp() * cos_sim
                probs = torch.softmax(logits, dim=-1)
                scored = [
                    {
                        "text": t,
                        "probability": float(p),
                        "cosine_similarity": float(c),
                    }
                    for t, p, c in zip(
                        text_list,
                        probs.float().cpu().tolist(),
                        cos_sim.float().cpu().tolist(),
                    )
                ]
                scored.sort(key=lambda x: x["probability"], reverse=True)
                result["predictions"] = scored

        return result
