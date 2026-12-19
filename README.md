# ai-replicate-med

Remote-built [Cog](https://github.com/replicate/cog) containers for **5 computational pathology & microscopy models** deployed under [`light770` on Replicate](https://replicate.com/light770), with weights baked into each container image at build time (zero local disk usage, zero runtime Hugging Face downloads on cold boot).

![ai-replicate-med — 5 computational pathology & microscopy models on Replicate](./assets/models-overview.png)

## Deployed Models on Replicate

| Model | Domain | Upstream Weights | Replicate | License / Gating |
| :--- | :--- | :--- | :--- | :--- |
| **Cellpose-SAM** | Cellular segmentation (microscopy) | `mouseland/cellpose-sam` (`cpsam_v2`) | [replicate.com/light770/cellpose-sam](https://replicate.com/light770/cellpose-sam) | BSD-3-Clause (open) |
| **Patho-R1-7B** | Multimodal pathology reasoning VLM | `WenchuanZhang/Patho-R1-7B` | [replicate.com/light770/patho-r1-7b](https://replicate.com/light770/patho-r1-7b) | CC-BY-NC-ND-4.0 (~16.6 GB) |
| **KEEP** | Pathology vision-language foundation model | `Astaxanthin/KEEP` | [replicate.com/light770/keep](https://replicate.com/light770/keep) | MIT (open) |
| **Phikon-v2** | Histopathology foundation encoder | `owkin/phikon-v2` | [replicate.com/light770/phikon-v2](https://replicate.com/light770/phikon-v2) | Owkin Non-Commercial |
| **HistoPLUS** | Cell & nuclei detection in histopathology | `Owkin-Bioptimus/histoplus` | [replicate.com/light770/histoplus](https://replicate.com/light770/histoplus) | CC-BY-NC-ND-4.0 (HF gated) |

> **License note:** `phikon-v2`, `histoplus`, and `patho-r1-7b` carry non-commercial / restricted upstream licenses. Verify compliance with each model's terms before use.

## Remote Builds via GitHub Actions

Trigger `.github/workflows/push-models.yml` from **Actions → Build and Push Models to Replicate → Run workflow** or via `gh`:

```bash
gh workflow run push-models.yml -f model=phikon-v2
```

Required repository secrets:
- `REPLICATE_API_TOKEN` (or `REPLICATE_CLI_AUTH_TOKEN` from `https://replicate.com/auth/token`)
- `HUGGING_FACE_HUB_TOKEN`

### Unlocking `histoplus`

`Owkin-Bioptimus/histoplus` is gated on Hugging Face. Accept the access terms on [Hugging Face](https://huggingface.co/Owkin-Bioptimus/histoplus), then run:

```bash
gh workflow run push-models.yml -f model=histoplus
```

### Cloud VM Fallback (for `patho-r1-7b`, ~16.6 GB)

If `patho-r1-7b` exceeds the GitHub Actions runner disk (~45 GB after cleanup), spin up a CPU-only cloud VM with 100 GB disk + Docker and run:

```bash
export REPLICATE_API_TOKEN="r8_..."
export HUGGING_FACE_HUB_TOKEN="hf_..."
./scripts/push_from_vm.sh patho-r1-7b
```

---

Part of [Elie Annestay](https://annestay.com/synbio/)'s explorations in computational biology & AI.
