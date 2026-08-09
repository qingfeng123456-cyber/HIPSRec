from __future__ import annotations

import argparse
import json
import os
import warnings
from logging import getLogger
from pathlib import Path
from typing import Any

# Some cloud images export an invalid value before NumPy/PyTorch are imported.
try:
    if int(os.environ.get("OMP_NUM_THREADS", "1")) < 1:
        os.environ["OMP_NUM_THREADS"] = "1"
except ValueError:
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import T5Config, T5ForConditionalGeneration

from data import Collator, SequentialSplitDataset, load_split_data
from model import Model
from trainer import Trainer
from utils import get_file_name, get_local_time, init_logger, init_seed, log, safe_load
from vq import RQVAE

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "scientific.yaml"


def _json_ready(value: Any) -> Any:
    """Convert common training values to JSON/YAML-safe Python objects."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    return value


def parse_arguments() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Train and evaluate HIPSRec on one dataset."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="Path to a YAML configuration file (default: Scientific).",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate the configuration and required data files, then exit.",
    )
    return parser.parse_known_args()


def _parse_overrides(arguments: list[str]) -> dict[str, Any]:
    """Parse safe ``--key=value`` command-line overrides."""
    overrides: dict[str, Any] = {}
    for argument in arguments:
        if not argument.startswith("--") or "=" not in argument:
            raise ValueError(
                f"Invalid override {argument!r}; expected --key=value."
            )
        key, raw_value = argument[2:].split("=", 1)
        if not key:
            raise ValueError(f"Invalid override {argument!r}: empty key.")
        overrides[key] = yaml.safe_load(raw_value)
    return overrides


def _resolve_config_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path.resolve()
    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (PROJECT_ROOT / path).resolve()


def _resolve_project_path(raw_path: str | Path) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _apply_declared_module_settings(config: dict[str, Any]) -> None:
    """Map the readable YAML module block to the model/trainer interface."""
    modules = config.get("innovation_modules", {}) or {}
    item = modules.get("item_structure", {}) or {}
    depth = modules.get("depth_decoder", {}) or {}
    training = modules.get("training", {}) or {}

    for source, destination in {
        "encoder_layers": "item_encoder_layers",
        "encoder_heads": "item_encoder_heads",
        "encoder_ffn": "item_encoder_ffn",
        "encoder_dropout": "item_encoder_dropout",
    }.items():
        if source in item:
            config[destination] = item[source]

    for source, destination in {
        "adapter_heads": "depth_decoder_heads",
        "adapter_ffn": "depth_decoder_ffn",
        "semantic_code_length": "semantic_code_length",
    }.items():
        if source in depth:
            config[destination] = depth[source]

    for source, destination in {
        "auxiliary_code_loss_weight": "rec_aux_code_loss",
        "prefix_loss_weight": "prefix_loss_weight",
        "prefix_weight_eta": "prefix_weight_eta",
        "lookahead_aux_ratio": "lookahead_aux_ratio",
        "code_level_weights": "code_level_weights",
    }.items():
        if source in training:
            config[destination] = training[source]

    config["use_item_structure"] = bool(item.get("enabled", True))
    config["use_depth_decoder"] = bool(depth.get("enabled", True))
    config["use_transition_bias"] = bool(depth.get("transition_bias", True))
    config["constrained_decode"] = bool(depth.get("constrained_decode", True))


def _finalize_module_dependencies(config: dict[str, Any]) -> None:
    config.setdefault("use_item_structure", True)
    config.setdefault("use_depth_decoder", True)
    config.setdefault("use_transition_bias", True)
    config.setdefault("constrained_decode", True)

    if not bool(config["use_depth_decoder"]):
        config["use_transition_bias"] = False
        config["constrained_decode"] = False
        config["prefix_loss_weight"] = 0.0
        config["prefix_weight_eta"] = 0.0
    if not bool(config["use_item_structure"]) and not bool(
        config["use_depth_decoder"]
    ):
        config["rec_aux_code_loss"] = 0.0


def load_config(config_path: Path, overrides: list[str]) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise TypeError(f"Configuration root must be a mapping: {config_path}")

    _apply_declared_module_settings(config)
    config.update(_parse_overrides(overrides))
    _finalize_module_dependencies(config)

    config["data_path"] = str(_resolve_project_path(config["data_path"]))
    config["rqvae_path"] = str(_resolve_project_path(config["rqvae_path"]))
    config["log_dir"] = str(_resolve_project_path(config.get("log_dir", "./logs")))
    config["output_dir"] = str(
        _resolve_project_path(config.get("output_dir", "./outputs"))
    )
    return config


def required_dataset_files(config: dict[str, Any]) -> list[Path]:
    data_root = Path(str(config["data_path"]))
    dataset = str(config["dataset"])
    dataset_dir = data_root / dataset
    split_stem = dataset_dir / dataset
    return [
        Path(str(split_stem) + str(config["map_path"])),
        Path(str(split_stem) + ".train.jsonl"),
        Path(str(split_stem) + ".valid.jsonl"),
        Path(str(split_stem) + ".test.jsonl"),
        dataset_dir / str(config["semantic_emb_path"]),
        Path(str(config["rqvae_path"])),
    ]


def validate_config(config: dict[str, Any], require_files: bool = True) -> list[Path]:
    required_keys = {
        "dataset",
        "data_path",
        "map_path",
        "semantic_emb_path",
        "rqvae_path",
        "code_num",
        "code_length",
        "num_emb_list",
    }
    missing_keys = sorted(required_keys.difference(config))
    if missing_keys:
        raise KeyError("Missing required configuration keys: " + ", ".join(missing_keys))

    code_length = int(config["code_length"])
    if code_length < 2:
        raise ValueError("code_length must be at least 2")
    if len(config["num_emb_list"]) != code_length - 1:
        raise ValueError("num_emb_list must contain code_length - 1 entries")
    if int(config.get("semantic_code_length", code_length - 1)) > code_length - 1:
        raise ValueError("semantic_code_length cannot include the uniqueness token")

    paths = required_dataset_files(config)
    if require_files:
        missing_files = [path for path in paths if not path.is_file()]
        if missing_files:
            formatted = "\n".join(f"  - {path}" for path in missing_files)
            raise FileNotFoundError(
                "Required dataset files are missing. Expected the canonical "
                f"RQVAE/dataset/<dataset>/ layout:\n{formatted}"
            )
    return paths


def build_recommender(config: dict[str, Any], num_items: int) -> Model:
    model_config = T5Config(
        num_layers=config["encoder_layers"],
        num_decoder_layers=config["decoder_layers"],
        d_model=config["d_model"],
        d_ff=config["d_ff"],
        num_heads=config["num_heads"],
        d_kv=config["d_kv"],
        dropout_rate=config["dropout_rate"],
        activation_function=config["activation_function"],
        vocab_size=1,
        pad_token_id=0,
        eos_token_id=300,
        decoder_start_token_id=0,
        feed_forward_proj=config["feed_forward_proj"],
        n_positions=config["max_length"],
    )
    backbone = T5ForConditionalGeneration(config=model_config)
    return Model(
        config=config,
        model=backbone,
        n_items=num_items,
        code_length=config["code_length"],
        code_number=config["code_num"],
    )


def train(config: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)

    logger = getLogger()
    accelerator: Accelerator = config["accelerator"]
    log(f'Device: {config["device"]}', accelerator, logger)
    log(
        "Modules: "
        f'item_structure={config["use_item_structure"]}, '
        f'depth_decoder={config["use_depth_decoder"]}, '
        f'transition_bias={config["use_transition_bias"]}, '
        f'constrained_decode={config["constrained_decode"]}',
        accelerator,
        logger,
    )

    _, num_items, train_split, valid_split, test_split = load_split_data(config)
    model_rec = build_recommender(config, num_items)

    data_root = Path(str(config["data_path"]))
    embedding_path = (
        data_root / str(config["dataset"]) / str(config["semantic_emb_path"])
    )
    semantic_embeddings = np.load(embedding_path)
    target = model_rec.semantic_embedding.weight.data[1:]
    if tuple(semantic_embeddings.shape) != tuple(target.shape):
        raise ValueError(
            "Semantic embedding shape mismatch: "
            f"file={semantic_embeddings.shape}, model={tuple(target.shape)}"
        )
    target.copy_(torch.as_tensor(semantic_embeddings, dtype=target.dtype))

    model_id = RQVAE(config=config, in_dim=model_rec.semantic_hidden_size)
    safe_load(model_id, config["rqvae_path"], verbose)
    log(model_rec, accelerator, logger)
    log(model_id, accelerator, logger)

    train_dataset = SequentialSplitDataset(config, num_items, train_split)
    valid_dataset = SequentialSplitDataset(config, num_items, valid_split)
    test_dataset = SequentialSplitDataset(config, num_items, test_split)
    collator = Collator(eos_token_id=-1, pad_token_id=0, max_length=config["max_length"])
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        num_workers=config["num_workers"],
        collate_fn=collator,
        batch_size=config["batch_size"],
        shuffle=True,
        pin_memory=pin_memory,
    )
    valid_loader = DataLoader(
        valid_dataset,
        num_workers=config["num_workers"],
        collate_fn=collator,
        batch_size=config["eval_batch_size"],
        shuffle=False,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        num_workers=config["num_workers"],
        collate_fn=collator,
        batch_size=config["eval_batch_size"],
        shuffle=False,
        pin_memory=pin_memory,
    )

    trainer = Trainer(
        config=config,
        model_rec=model_rec,
        model_id=model_id,
        accelerator=accelerator,
        train_data=train_loader,
        valid_data=valid_loader,
        test_data=test_loader,
        eos_token_id=-1,
    )

    pre_best = trainer.train(verbose=verbose)
    pre_test = trainer.test(verbose=verbose)
    finetune_best = trainer.finetune(verbose=verbose)
    final_test = trainer.test(verbose=verbose)

    result = {
        "pre_best_validation": pre_best,
        "pre_test": pre_test,
        "best_validation": finetune_best,
        "test": final_test,
    }
    if accelerator.is_main_process:
        for name, value in result.items():
            log(f"{name}: {value}", accelerator, logger)
    return result


def main() -> None:
    args, unknown = parse_arguments()
    config_path = _resolve_config_path(args.config)
    config = load_config(config_path, unknown)
    expected_paths = validate_config(config, require_files=True)

    if args.check_config:
        print(f"Configuration is valid: {config_path}")
        for path in expected_paths:
            print(f"  OK  {path}")
        return

    accelerator = Accelerator()
    config["accelerator"] = accelerator
    config["device"] = accelerator.device
    config["use_ddp"] = accelerator.num_processes > 1
    config["run_local_time"] = get_local_time()

    checkpoint_name = get_file_name(config)
    config["save_path"] = str(
        Path(config["output_dir"])
        / "checkpoints"
        / str(config["dataset"])
        / checkpoint_name
    )
    run_directory = Path(config["save_path"])
    if accelerator.is_main_process:
        run_directory.mkdir(parents=True, exist_ok=True)
        snapshot = {
            key: _json_ready(value)
            for key, value in config.items()
            if key not in {"accelerator", "device"}
        }
        with (run_directory / "run_config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(snapshot, handle, sort_keys=False, allow_unicode=True)
    accelerator.wait_for_everyone()

    result = train(config, verbose=accelerator.is_main_process)
    if accelerator.is_main_process:
        with (run_directory / "results.json").open("w", encoding="utf-8") as handle:
            json.dump(_json_ready(result), handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
