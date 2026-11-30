# ai-replicate-med

Remote-built [Cog](https://github.com/replicate/cog) containers for 5 computational pathology & microscopy models deployed under **`light770`** on Replicate, with all weights baked into the container images during build time (zero local disk usage, zero runtime Hugging Face downloads on cold boot).

## Models

| Model | Source | Replicate | License / Gating |
| :--- | :--- | :--- | :--- |
| `cellpose-sam` | `mouseland/cellpose-sam` (`cpsam_v2`) | `https://replicate.com/light770/cellpose-sam` | BSD-3-Clause (open) |
| `phikon-v2` | `owkin/phikon-v2` | `https://replicate.com/light770/phikon-v2` | Owkin Non-Commercial |
| `keep` | `Astaxanthin/KEEP` | `https://replicate.com/light770/keep` | MIT (open) |
| `histoplus` | `Owkin-Bioptimus/histoplus` | `https://replicate.com/light770/histoplus` | CC-BY-NC-ND-4.0 (**HF gated**) |
| `patho-r1-7b` | `WenchuanZhang/Patho-R1-7B` | `https://replicate.com/light770/patho-r1-7b` | CC-BY-NC-ND-4.0 (open weights, ~16.6 GB) |

> **Important:** `phikon-v2`, `histoplus`, and `patho-r1-7b` carry non-commercial / restricted licenses. Ensure your Replicate visibility and usage comply with each model's license terms.

## Remote Builds via GitHub Actions

Trigger `.github/workflows/push-models.yml` from **Actions -> Build and Push Models to Replicate -> Run workflow** or via `gh`:

```bash
gh workflow run push-models.yml -f model=phikon-v2
```

Required repository secrets:
- `REPLICATE_API_TOKEN` (or `REPLICATE_CLI_AUTH_TOKEN` from `https://replicate.com/auth/token`)
- `HUGGING_FACE_HUB_TOKEN`

### Unlocking `histoplus`

`Owkin-Bioptimus/histoplus` is gated on Hugging Face. Visit `https://huggingface.co/Owkin-Bioptimus/histoplus` while logged into your Hugging Face account, accept the access terms, and then trigger:

```bash
gh workflow run push-models.yml -f model=histoplus
```

### Cloud VM Fallback (for `patho-r1-7b` ~16.6 GB)

If `patho-r1-7b` exceeds the GitHub Actions runner disk (~45 GB after cleanup), spin up any CPU-only cloud VM with 100 GB disk + Docker and run:

```bash
export REPLICATE_API_TOKEN="r8_..."
export HUGGING_FACE_HUB_TOKEN="hf_..."
./scripts/push_from_vm.sh patho-r1-7b
```
