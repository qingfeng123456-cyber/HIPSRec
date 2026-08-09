from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("TORCH_USE_CUDA_DSA", "0")
try:
    if int(os.environ.get("OMP_NUM_THREADS", "1")) < 1:
        os.environ["OMP_NUM_THREADS"] = "1"
except ValueError:
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.rqvae import RQVAE
from trainer import Trainer

PROJECT_ROOT = Path(__file__).resolve().parent


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain an RQ-VAE tokenizer")

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--eval_step", type=int, default=50)
    parser.add_argument("--learner", type=str, default="AdamW")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler_type", type=str, default="linear")
    parser.add_argument("--warmup_epochs", type=int, default=50)
    parser.add_argument(
        "--data_path",
        type=str,
        default="dataset/scientific/scientific_emb_256.npy",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )

    parser.add_argument(
        "--num_emb_list", type=int, nargs="+", default=[256, 256, 256]
    )
    parser.add_argument("--e_dim", type=int, default=128)
    parser.add_argument("--quant_loss_weight", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--layers", type=int, nargs="+", default=[512, 256])
    parser.add_argument("--dropout_prob", type=float, default=0.0)
    parser.add_argument("--bn", type=str_to_bool, default=False)
    parser.add_argument("--loss_type", type=str, default="mse")
    parser.add_argument("--dist", type=str, default="l2")
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--vq_type", type=str, default="vq")
    parser.add_argument("--h_dim", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--kmeans_init", type=str_to_bool, default=False)
    parser.add_argument("--kmeans_iters", type=int, default=100)
    parser.add_argument(
        "--sk_epsilons", type=float, nargs="+", default=[0.0, 0.0, 0.0]
    )
    parser.add_argument("--sk_iters", type=int, default=50)
    parser.add_argument("--moving_avg_decay", type=float, default=0.99)

    parser.add_argument("--save_limit", type=int, default=3)
    parser.add_argument(
        "--ckpt_dir", type=str, default="rqvae_ckpt/scientific"
    )
    return parser.parse_args()


def resolve_local_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    seed = 2024
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args = parse_args()
    args.data_path = str(resolve_local_path(args.data_path))
    args.ckpt_dir = str(resolve_local_path(args.ckpt_dir))
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)

    if not Path(args.data_path).is_file():
        raise FileNotFoundError(f"Embedding file not found: {args.data_path}")

    print(args)
    data = EmbDataset(args.data_path)
    model = RQVAE(args=args, in_dim=data.dim)
    data_loader = DataLoader(
        data,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    trainer = Trainer(args, model, len(data_loader))
    best_loss, best_collision_rate = trainer.fit(data_loader)
    print("Best Loss", best_loss)
    print("Best Collision Rate", best_collision_rate)


if __name__ == "__main__":
    main()
