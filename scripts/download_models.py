"""Download only the weights each candidate needs (fp16 / safetensors), to save disk."""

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

if __name__ == "__main__":
    for repo, patterns in DOWNLOADS.items():
        print("downloading", repo, flush=True)
        snapshot_download(repo, allow_patterns=patterns)
        print("done", repo, flush=True)
