"""Checkpoint loading into the model's sharded parameters."""

from __future__ import annotations

from glob import glob
from os import path as osp

import torch
from safetensors import safe_open
from torch import nn

from nanovllm.layers.base import LoadableParameter, ShardId


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, model_path: str) -> None:
    packed_modules_mapping: dict[str, tuple[str, ShardId]] = getattr(
        model,
        "packed_modules_mapping",
        {},
    )
    for file in sorted(glob(osp.join(model_path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():  # noqa: SIM118 - PySafeOpen is not iterable
                for packed_name, (param_prefix, shard_id) in packed_modules_mapping.items():
                    if packed_name not in weight_name:
                        continue
                    param_name = weight_name.replace(packed_name, param_prefix)
                    param = _get_loadable_parameter(model, param_name)
                    param.weight_loader(param, f.get_tensor(weight_name), shard_id)
                    break
                else:
                    param = model.get_parameter(weight_name)
                    if isinstance(param, LoadableParameter):
                        param.weight_loader(param, f.get_tensor(weight_name))
                    else:
                        default_weight_loader(param, f.get_tensor(weight_name))


def _get_loadable_parameter(model: nn.Module, name: str) -> LoadableParameter:
    param = model.get_parameter(name)
    if not isinstance(param, LoadableParameter):
        raise TypeError(f"parameter {name!r} does not declare a weight_loader")
    return param


__all__ = ["default_weight_loader", "load_model"]
