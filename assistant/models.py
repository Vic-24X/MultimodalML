"""Load the local encoders and keep their input preprocessing together."""

import hashlib
from functools import cached_property
from pathlib import Path


def model_signature(directory: Path, recipe: str) -> str:
    digest = hashlib.sha256(recipe.encode())
    weights = directory / "model.safetensors"
    if not weights.is_file():
        raise ValueError(f"找不到本地模型权重：{weights}")
    files = sorted(directory.glob("*.json"))
    files.extend(sorted(directory.glob("*.model")))
    files.extend(sorted(directory.glob("1_Pooling/*.json")))
    for path in [weights, *files]:
        digest.update(path.relative_to(directory).as_posix().encode())
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def configure_torch(config):
    import torch

    torch.set_num_threads(config.threads)
    if config.device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用。请检查当前节点的 GPU，或使用 --device cpu。")
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS 不可用。请使用 --device cpu。")
    return config.device


class TextEncoder:
    def __init__(self, config):
        self.config = config

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            str(self.config.text_model), device=configure_torch(self.config), local_files_only=True
        )

    def encode(self, texts, *, query=False):
        prefix = "query: " if query else "passage: "
        return self.model.encode(
            [prefix + text for text in texts],
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


class ImageEncoder:
    def __init__(self, config):
        self.config = config

    @cached_property
    def backend(self):
        import torch
        from transformers import AutoModel, AutoProcessor

        device = configure_torch(self.config)
        processor = AutoProcessor.from_pretrained(
            self.config.image_model, local_files_only=True, use_fast=False
        )
        model = AutoModel.from_pretrained(
            self.config.image_model, local_files_only=True
        ).eval().to(device)
        return torch, device, processor, model

    def _features(self, inputs, encode):
        torch, device, _, _ = self.backend
        with torch.inference_mode():
            vectors = encode(**inputs.to(device))
            return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()

    def images(self, images):
        _, _, processor, model = self.backend
        inputs = processor(images=images, return_tensors="pt")
        return self._features(inputs, model.get_image_features)

    def texts(self, texts):
        _, _, processor, model = self.backend
        inputs = processor(
            text=texts, padding="max_length", max_length=64, truncation=True,
            return_tensors="pt",
        )
        return self._features(inputs, model.get_text_features)
