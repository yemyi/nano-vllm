"""Model architecture registry (lazy imports, mirroring mini-sglang)."""

from __future__ import annotations

import importlib

from nanovllm.models.base import BaseLLMModel
from nanovllm.models.config import MODEL_TYPE_TO_ARCH, ModelConfig

#: HuggingFace architecture name -> (module under ``nanovllm.models``, class name)
MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "Qwen3ForCausalLM": (".qwen3", "Qwen3ForCausalLM"),
}


def get_model_class(architecture: str) -> type[BaseLLMModel]:
    if architecture not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model architecture: {architecture}. Supported: {sorted(MODEL_REGISTRY)}"
        )
    module_name, class_name = MODEL_REGISTRY[architecture]
    module = importlib.import_module(module_name, package=__package__)
    model_cls = getattr(module, class_name)
    assert isinstance(model_cls, type) and issubclass(model_cls, BaseLLMModel)
    return model_cls


def create_model(config: ModelConfig) -> BaseLLMModel:
    architecture = config.architectures[0]
    return get_model_class(architecture)(config)


__all__ = ["MODEL_REGISTRY", "MODEL_TYPE_TO_ARCH", "create_model", "get_model_class"]
