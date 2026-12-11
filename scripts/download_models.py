"""Download only the weights each model needs (fp16 / safetensors), to save disk.

Run: ``uv run python scripts/download_models.py`` (Track A) or ``... --track-b``.
"""

from huggingface_hub import snapshot_download

CONFIG = ["*.json", "*.txt", "tokenizer/*", "scheduler/*", "*.model"]

DOWNLOADS = {
    "stabilityai/sd-turbo": [*CONFIG, "text_encoder/model.fp16.safetensors",
                             "unet/diffusion_pytorch_model.fp16.safetensors",
                             "vae/diffusion_pytorch_model.fp16.safetensors"],
    "IDKiro/sdxs-512-0.9": [*CONFIG, "text_encoder/model.safetensors",
                            "unet/diffusion_pytorch_model.safetensors",
                            "vae/diffusion_pytorch_model.safetensors",
                            "vae_large/diffusion_pytorch_model.safetensors"],
    "nota-ai/bk-sdm-tiny": [*CONFIG, "text_encoder/model.fp16.safetensors",
                            "unet/diffusion_pytorch_model.fp16.safetensors",
                            "vae/diffusion_pytorch_model.fp16.safetensors"],
    "madebyollin/taesd": [*CONFIG, "diffusion_pytorch_model.safetensors"],
    "latent-consistency/lcm-lora-sdv1-5": [*CONFIG, "pytorch_lora_weights.safetensors"],
    "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers": [
        *CONFIG, "text_encoder/*", "transformer/*", "vae/*"],
}

# Track A (semantic painting): regular SD 1.5 with its text encoder + segmentation ControlNet.
TRACK_A = {
    "stable-diffusion-v1-5/stable-diffusion-v1-5": [
        *CONFIG, "text_encoder/model.fp16.safetensors",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors"],
    "lllyasviel/control_v11p_sd15_seg": [*CONFIG, "diffusion_pytorch_model.fp16.safetensors"],
}


def download_track_a():
    for repo, patterns in TRACK_A.items():
        print("downloading", repo, flush=True)
        snapshot_download(repo, allow_patterns=patterns)
        print("done", repo, flush=True)


if __name__ == "__main__":
    import sys

    # Default: Track A models (current research). `--track-b` fetches the paused
    # deployment track's distilled candidates.
    if "--track-b" in sys.argv:
        for repo, patterns in DOWNLOADS.items():
            print("downloading", repo, flush=True)
            snapshot_download(repo, allow_patterns=patterns)
            print("done", repo, flush=True)
    else:
        download_track_a()
