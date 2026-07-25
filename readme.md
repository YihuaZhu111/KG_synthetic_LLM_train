<h1 align="center">Memorization, Emergence, and Explaining Reversal Failures</h1>

<p align="center"><strong>A Controlled Study of Relational Semantics in LLMs</strong></p>

<p align="center">
  Official implementation of our <strong>ACL 2026 Long Paper</strong>
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.acl-long.1688/"><img src="https://img.shields.io/badge/ACL-2026-8a2be2" alt="ACL 2026"></a>
  <a href="https://aclanthology.org/2026.acl-long.1688/"><img src="https://img.shields.io/badge/Paper-ACL%20Anthology-blue" alt="Paper"></a>
  <a href="https://arxiv.org/abs/2601.02931"><img src="https://img.shields.io/badge/arXiv-2601.02931-b31b1b" alt="arXiv"></a>
  <a href="https://doi.org/10.18653/v1/2026.acl-long.1688"><img src="https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2026.acl--long.1688-lightgrey" alt="DOI"></a>
</p>

<p align="center">
  Yihua Zhu · Qianying Liu · Jiaxin Wang · Fei Cheng · Chaoran Liu ·<br>
  Akiko Aizawa · Sadao Kurohashi · Hidetoshi Shimodaira
</p>

<p align="center">
  Kyoto University · University of Tokyo · NII LLMC · RIKEN
</p>

## Overview

Do autoregressive language models learn the abstract logical semantics carried by relational words, or do they merely memorize surface-level co-occurrence patterns?

We introduce a fully controlled, knowledge-graph-based synthetic framework for studying symmetric relations (e.g., *friend*) and inverse relation pairs (e.g., *father/son*). GPT-style autoregressive models are trained from scratch and evaluated at three levels:

1. **Memorization:** recalling relational facts observed during training.
2. **Logical inference:** recovering symmetric or inverse facts that are logically implied but never explicitly stated.
3. **In-context generalization:** applying learned relational rules to previously unseen entities.

We further use order-matched forward/reverse evaluations and a diffusion-language-model baseline to distinguish failures of relational semantics from the order bias induced by left-to-right generation.

## Key Findings

- **Relational semantics emerge through a sharp phase transition.** With sufficient logic-bearing supervision, generalization changes from near zero to near perfect rather than improving only gradually.
- **Large model depth is not required for emergence.** Rule-like generalization can arise in shallow models with only 2–3 Transformer layers.
- **Generalization has a distinct internal signature.** Successful models form stable, logic-relevant signals in intermediate layers, whereas unsuccessful models develop late and unstable signals that can degrade at the final layer.
- **The reversal curse is primarily an order-bias problem in our controlled setting.** Inversion and symmetry behave similarly under matched query orders; bidirectional training exposure largely removes the forward–reverse gap, while a diffusion-language-model baseline shows little order asymmetry.
- **The emergence pattern extends beyond the main from-scratch setup.** It also appears when continuing the training of pretrained GPT-2 and when studying a more complex compositional relation.

> [!NOTE]
> This repository contains the KG-synthetic data generator and the GPT-style autoregressive pre-training, SFT, and evaluation pipeline. The diffusion-language-model baseline reported in the paper is not included here.

## Experimental Pipeline

```text
KG triples → synthetic corpus → GPT-style pre-training → QA-based SFT → evaluation
```

The controlled variables used throughout the paper and code are:

| Symbol | Code parameter | Meaning |
|---|---|---|
| `N` | `examples_1_count` / `N` | Number of training graphs or samples |
| `K` | `repeat_times` / `K` | Number of verbalization templates per graph |
| `L` | `n_layer` / `N_LAYER` | Number of Transformer layers |
| `E` | `max_iters` / `PRETRAIN_ITERS` | Number of training iterations |

## Repository Structure

```text
.
├── data/
│   ├── synthetic_data_generation.py  # Generate training, SFT, and evaluation data
│   └── prepare.py                    # Tokenize text into train.bin and val.bin
├── config/
│   ├── train_gpt2.py                 # Pre-training configuration
│   └── finetune_gpt2.py              # SFT configuration
├── test/
│   ├── batch_evaluate.py             # Batch evaluation entry point
│   ├── evaluate_model.py             # Evaluation implementation
│   └── batch_config_example*.json    # Evaluation configuration examples
├── model.py                          # GPT model implementation
├── train.py                          # Pre-training and SFT entry point
└── run_pipeline.sh                   # End-to-end reproducibility pipeline
```

## Requirements

The default training setup uses CUDA and was run with **8 × NVIDIA A100 40 GB GPUs**. Adjust the number of processes and batch-related parameters to match your hardware. The end-to-end shell script is intended for a GNU/Linux environment, and model compilation requires PyTorch 2.0 or later.

Install the Python dependencies:

```bash
pip install torch numpy transformers datasets tiktoken wandb tqdm
```

## Quick Start

Clone the repository and enter its root directory:

```bash
git clone https://github.com/YihuaZhu111/KG_synthetic_LLM_train.git
cd KG_synthetic_LLM_train
```

Open `run_pipeline.sh` and review the **USER PARAMETERS** block, then run:

```bash
bash run_pipeline.sh
```

The script runs the complete workflow:

1. Synthetic data generation
2. Tokenization of the pre-training corpus
3. GPT-style pre-training
4. Tokenization of the SFT corpus
5. Supervised fine-tuning
6. Evaluation

Parameters can also be overridden without editing the script. For example:

```bash
NPROC=4 PRETRAIN_ITERS=8000 USE_WANDB=false bash run_pipeline.sh
```

Frequently used options include:

| Variable | Default | Description |
|---|---:|---|
| `NPROC` | `8` | Number of GPU processes |
| `CUDA_VISIBLE_DEVICES` | all | Visible GPU IDs, e.g. `0,1,2,3` |
| `N` | `20000` | Number of training samples |
| `K` | `10` | Number of templates |
| `N_LAYER` | `12` | Number of Transformer layers |
| `PRETRAIN_ITERS` | `5000` | Pre-training iterations |
| `SFT_ITERS` | `2000` | Additional SFT iterations |
| `USE_WANDB` | `false` | Enable Weights & Biases logging |
| `RUN_DATAGEN` | `true` | Run data generation |
| `RUN_PRETRAIN` | `true` | Run tokenization and pre-training |
| `RUN_SFT` | `true` | Run tokenization and SFT |
| `RUN_EVAL` | `true` | Run evaluation |

To evaluate existing checkpoints without retraining:

```bash
RUN_DATAGEN=false \
RUN_PRETRAIN=false \
RUN_SFT=false \
RUN_EVAL=true \
GEN_FOLDER=synthetic_data_forward_20000+500x10_YYYYMMDD_HHMMSS \
bash run_pipeline.sh
```

The pipeline modifies the data and training configuration files to apply the selected parameters and creates one-time `.orig` backups. Restore the original files with:

```bash
bash run_pipeline.sh restore
```

## Outputs

| Path | Description |
|---|---|
| `data/synthetic_data_forward_*/` | Generated pre-training, SFT, and evaluation text files |
| `data/train.bin`, `data/val.bin` | Tokenized corpus for the active training stage |
| `out/ckpt.pt` | Pre-trained checkpoint |
| `out_ft/ckpt.pt` | SFT checkpoint |
| `batch_evaluation_results/` | JSON results and text summaries |
| `evaluation_logs/` | Per-question evaluation logs |
| `pipeline_logs/` | End-to-end pipeline logs |

## Manual Workflow

<details>
<summary>Expand the step-by-step commands</summary>

### 1. Generate synthetic data

Edit the following variables near the top of `data/synthetic_data_generation.py`:

```python
examples_1_count = 20000  # N: number of training samples
repeat_times = 10         # K: number of templates
examples_2_count = 500    # evaluation samples
qa_out_of_context_count = 300
```

Run the generator from the `data/` directory so its timestamped output folder is created there:

```bash
cd data
python synthetic_data_generation.py
cd ..
```

The generated folder contains the pre-training corpus, the SFT corpus, and all evaluation files.

### 2. Tokenize the pre-training corpus

Set `data_file` in `data/prepare.py` to the generated pre-training corpus, then run:

```bash
python data/prepare.py
```

This creates `data/train.bin` and `data/val.bin`.

### 3. Pre-train

Adjust `config/train_gpt2.py` as needed and launch distributed training:

```bash
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py
```

The checkpoint is written to `out/ckpt.pt`.

### 4. Supervised fine-tuning

Point `data/prepare.py` to the generated SFT corpus and run it again. Tokenize the pre-training and SFT corpora separately; both stages use `data/train.bin` and `data/val.bin`.

Copy the pre-trained checkpoint into the SFT output directory:

```bash
mkdir -p out_ft
cp out/ckpt.pt out_ft/ckpt.pt
```

Set `max_iters` in `config/finetune_gpt2.py` according to:

```text
SFT iterations = max_iters - saved pre-training iteration
```

Then run:

```bash
torchrun --standalone --nproc_per_node=8 train.py config/finetune_gpt2.py
```

The fine-tuned checkpoint is written to `out_ft/ckpt.pt`.

### 5. Evaluate

Update the dataset paths in the two JSON files under `test/`, then run completion-based ICL evaluation on the pre-trained checkpoint:

```bash
python test/batch_evaluate.py \
  --out_dir out \
  --config test/batch_config_example_no_ft.json
```

Run the remaining evaluations on the SFT checkpoint:

```bash
python test/batch_evaluate.py \
  --config test/batch_config_example.json
```

</details>

## Evaluation Sets

| File pattern | Evaluation |
|---|---|
| `qa_completion_people_*` | Memorize QA (people), reverse order |
| `qa_completion_people_forward_*` | Memorize QA (people), forward order |
| `qa_completion_job_*` | Memorize QA (job), reverse order |
| `qa_completion_job_forward_*` | Memorize QA (job), forward order |
| `qa_inversion_forward_*` | Logic QA (inversion), forward order |
| `qa_inversion_reverse_*` | Logic QA (inversion), reverse order |
| `qa_symmetry_forward*` | Logic QA (symmetry), forward order |
| `qa_symmetry_reverse_*` | Logic QA (symmetry), reverse order |
| `qa_in_context_{inversion,symmetry}_*.txt` | Completion-based ICL Logic QA; no SFT |
| `qa_in_context_*_qa_format_{forward,reverse}_*.txt` | QA-based ICL Logic QA; evaluated after SFT |

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{zhu-etal-2026-memorization,
    title = "Memorization, Emergence, and Explaining Reversal Failures: A Controlled Study of Relational Semantics in {LLM}s",
    author = "Zhu, Yihua  and
      Liu, Qianying  and
      Wang, Jiaxin  and
      Cheng, Fei  and
      Liu, Chaoran  and
      Aizawa, Akiko  and
      Kurohashi, Sadao  and
      Shimodaira, Hidetoshi",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1688/",
    doi = "10.18653/v1/2026.acl-long.1688",
    pages = "36425--36443",
    ISBN = "979-8-89176-390-6"
}
```

## Paper

- [ACL Anthology](https://aclanthology.org/2026.acl-long.1688/)
- [PDF](https://aclanthology.org/2026.acl-long.1688.pdf)
- [arXiv:2601.02931](https://arxiv.org/abs/2601.02931)
- [DOI: 10.18653/v1/2026.acl-long.1688](https://doi.org/10.18653/v1/2026.acl-long.1688)
