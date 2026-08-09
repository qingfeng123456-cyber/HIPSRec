# HIPSRec

This repository contains the PyTorch implementation of **HIPSRec: Preserving
Hierarchical Item and Prefix Structure for Semantic ID-Based Generative
Recommendation**.

HIPSRec extends an end-to-end Semantic ID (SID) recommendation pipeline with
two complementary components:

1. **Item-aware dual-branch history encoding** preserves both the ordered SID
   tokens of each historical item and its item-level semantic representation.
2. **Prefix- and depth-aware SID decoding** conditions each prediction level on
   its visible prefix and restricts beam search to valid catalog paths.

Both components are optional and can be controlled from the final
`innovation_modules` block of every dataset configuration.

![HIPSRec overview](asset/hipsrec_overview.png)

## Environment

The reference environment uses Python 3.10, PyTorch 2.4.0 and CUDA 12.1.

```bash
conda create -n hipsrec python=3.10 -y
conda activate hipsrec
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

For a different CUDA version, install the matching PyTorch wheel first and then
install the remaining requirements.

## Data and pretrained tokenizer

The processed interaction files, item embeddings and pretrained RQ-VAE
weights used by the upstream pipeline are available from the
[ETEGRec data folder](https://drive.google.com/drive/folders/1KiPpB7uq7eFc4qB74cFOxhtY3H8nWgAI?usp=sharing).
Place the files in the following canonical layout (do not add a second nested
dataset directory):

```text
RQVAE/dataset/
├── scientific/
│   ├── scientific.emb_map.json
│   ├── scientific.train.jsonl
│   ├── scientific.valid.jsonl
│   ├── scientific.test.jsonl
│   ├── scientific_emb_256.npy
│   └── 256-512-256-128.rqvae.pth
├── instrument/
│   ├── instrument.emb_map.json
│   ├── instrument.train.jsonl
│   ├── instrument.valid.jsonl
│   ├── instrument.test.jsonl
│   ├── instrument_emb_256.npy
│   └── 256-512-256-128.rqvae.pth
└── game/
    ├── game.emb_map.json
    ├── game.train.jsonl
    ├── game.valid.jsonl
    ├── game.test.jsonl
    ├── game_emb_256.npy
    └── 256-512-256-128.rqvae.pth
```

After placing the data, verify every configured path without starting training:

```bash
python main.py --config config/scientific.yaml --check-config
```

## Training and evaluation

The entry point performs the complete pipeline for one dataset: alternating
training, validation, checkpoint selection, test evaluation, fine-tuning and
final test evaluation.

```bash
# Scientific, with both HIPSRec components enabled
python main.py

# Other datasets
python main.py --config config/instrument.yaml
python main.py --config config/game.yaml
```

Logs and checkpoints are written under `outputs/logs/<dataset>/` and
`outputs/checkpoints/<dataset>/`, respectively. Each run directory also stores
the effective `run_config.yaml` and final `results.json`.

For distributed training, adjust `num_processes` in
`accelerate_config_ddp.yaml` to the available GPU count and run:

```bash
accelerate launch --config_file accelerate_config_ddp.yaml main.py \
  --config config/scientific.yaml
```

`run.sh` is a small wrapper around the same command:

```bash
bash run.sh config/scientific.yaml
```

## Ablation switches

The two `enabled` values at the end of each YAML file define the four controlled
variants:

| Variant | `item_structure.enabled` | `depth_decoder.enabled` |
|---|---:|---:|
| Base | `false` | `false` |
| Item structure only | `true` | `false` |
| Prefix/depth decoder only | `false` | `true` |
| HIPSRec | `true` | `true` |

For a temporary run, the switches can also be overridden without editing YAML:

```bash
python main.py --config config/scientific.yaml \
  --use_item_structure=false --use_depth_decoder=false
```

When the depth decoder is disabled, its transition bias, constrained decoding
and prefix loss are disabled automatically. When both components are disabled,
the additional code-level objective is also disabled.

## Optional RQ-VAE pretraining

The supplied checkpoints are sufficient for the main experiments. To pretrain
the tokenizer again:

```bash
cd RQVAE
bash run_pretrain.sh scientific
```

Replace `scientific` with `instrument` or `game` as needed. Point `rqvae_path`
in the corresponding configuration to the selected tokenizer checkpoint before
running the main pipeline. Both plain model state dictionaries and checkpoints
produced by the included pretraining script are accepted.

