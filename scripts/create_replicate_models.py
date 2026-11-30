"""Idempotently create the 5 pathology/biomedical models on Replicate."""

import json
import os
import sys
import urllib.error
import urllib.request

OWNER = "light770"
GITHUB_REPO = "https://github.com/Light770/ai-replicate-med"

MODELS = [
    {
        "name": "cellpose-sam",
        "hardware": "gpu-l40s",
        "visibility": "public",
        "description": "Cellpose-SAM (cpsam_v2) generalist cellular segmentation foundation model.",
        "github_url": f"{GITHUB_REPO}/tree/main/models/cellpose-sam",
        "paper_url": "https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1",
        "license_url": "https://huggingface.co/mouseland/cellpose-sam",
    },
    {
        "name": "phikon-v2",
        "hardware": "gpu-t4",
        "visibility": "public",
        "description": "Owkin Phikon-v2 (ViT-L/16 DINOv2) histology foundation model for 1024-dim patch feature extraction.",
        "github_url": f"{GITHUB_REPO}/tree/main/models/phikon-v2",
        "paper_url": "https://arxiv.org/abs/2409.09173",
        "license_url": "https://huggingface.co/owkin/phikon-v2/blob/main/LICENSE.pdf",
    },
    {
        "name": "keep",
        "hardware": "gpu-t4",
        "visibility": "public",
        "description": "KEEP (Knowledge-Enhanced Pathology) vision-language foundation model for zero-shot cancer diagnosis & embeddings.",
        "github_url": f"{GITHUB_REPO}/tree/main/models/keep",
        "paper_url": "https://www.cell.com/cancer-cell/fulltext/S1535-6108(26)00058-9",
        "license_url": "https://huggingface.co/Astaxanthin/KEEP",
    },
    {
        "name": "histoplus",
        "hardware": "gpu-l40s",
        "visibility": "public",
        "description": "Owkin-Bioptimus HistoPLUS (CellViT) cell detection, segmentation, and 14-class typing on H&E histology images.",
        "github_url": f"{GITHUB_REPO}/tree/main/models/histoplus",
        "paper_url": "https://arxiv.org/abs/2508.09926",
        "license_url": "https://huggingface.co/Owkin-Bioptimus/histoplus",
    },
    {
        "name": "patho-r1-7b",
        "hardware": "gpu-a100-large",
        "visibility": "public",
        "description": "Patho-R1-7B multimodal RL-trained pathology reasoning VLM (Qwen2.5-VL-7B).",
        "github_url": f"{GITHUB_REPO}/tree/main/models/patho-r1-7b",
        "paper_url": "https://arxiv.org/abs/2505.11404",
        "license_url": "https://huggingface.co/WenchuanZhang/Patho-R1-7B",
    },
]


def api_request(method: str, path: str, token: str, payload: dict | None = None) -> tuple[int, dict]:
    url = f"https://api.replicate.com/v1{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "curl/8.5.0",
        "Content-Type": "application/json",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def main() -> int:
    token = os.environ.get("REPLICATE_API_TOKEN", "").strip()
    if not token:
        print("ERROR: REPLICATE_API_TOKEN env var is required.", file=sys.stderr)
        return 1

    for spec in MODELS:
        name = spec["name"]
        status, _ = api_request("GET", f"/models/{OWNER}/{name}", token)
        if status == 200:
            print(f"[EXISTS] https://replicate.com/{OWNER}/{name}")
            continue

        body = {"owner": OWNER, **spec}
        c_status, c_resp = api_request("POST", "/models", token, body)
        if c_status in (200, 201):
            print(f"[CREATED] {c_resp.get('url')} (hardware={spec['hardware']})")
        else:
            print(f"[FAILED] {OWNER}/{name}: HTTP {c_status} -> {c_resp}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
