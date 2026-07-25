
## Quick Start (one script for the whole pipeline)

Instead of running every step below by hand (editing files, renaming, copying
checkpoints…), you can run the whole pipeline end-to-end with:

```bash
# 1) open run_pipeline.sh, set the parameters in the "用户参数 / USER PARAMETERS" block
# 2) then run:
bash run_pipeline.sh
```

It chains: data generation → tokenization → pre-training → SFT → evaluation,
and automatically wires up the generated folder/file names, `train.bin`/`val.bin`,
and the `out/` → `out_ft/` checkpoint copy for you. Restore any source files it
edited with `bash run_pipeline.sh restore`. The sections below remain as a
reference for what each step does.

## Requirements

Install the dependencies with:

```bash
pip install torch numpy transformers datasets tiktoken wandb tqdm
````

## Data Generation

First, generate the synthetic data.

1. Open `data/synthetic_data_generation.py` and modify **Line 14–15**:

   * `examples_1_count` corresponds to **N** in the paper (`num_train_samples`)
   * `repeat_times` corresponds to **K** in the paper (`num_templates`)

2. Run:

```bash
python synthetic_data_generation.py
```

After running the script, a new folder will be created containing all generated files, including:

* **Pre-training corpus** (e.g., `synthetic_logic_mixed_20000+500x_template_10.txt`)
* **SFT data** (e.g., `ft_qa_pair_data_20000x_template_10.txt`)
* Multiple **evaluation datasets**

3. Move the **pre-training** and **SFT** corpus files into the `data/` folder.

## Tokenization (Preparing `train.bin` / `valid.bin`)

After generating the corpus, tokenize it into binary files for pre-training / SFT.

1. Open `data/prepare.py` and modify **Line 46** to point to the target file you want to tokenize
   (either the pre-training corpus or the SFT corpus).

2. Run:

```bash
python prepare.py
```

This will produce `train.bin` and `valid.bin`.

⚠️ Note: You must tokenize **pre-training** and **SFT** corpora **separately** (run `prepare.py` twice with different inputs).

## Pre-training

1. Open `config/train_gpt2.py` and adjust the training parameters, e.g.:

   * `max_iters` (number of training iterations)
   * `n_layer` (number of transformer layers)

2. Run pre-training:

```bash
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2.py
```

We trained using **8× A100 40GB GPUs**, hence `--nproc_per_node=8`. You can change it based on your hardware setup.

After training, you will obtain `ckpt.pt` in the `out/` directory, which is the pre-trained checkpoint.

## SFT (Supervised Fine-Tuning)

1. Generate and tokenize the SFT data following the steps in **Data Generation** and **Tokenization**.

2. Copy (do **not** move) the pre-trained checkpoint `out/ckpt.pt` into `out_ft/`.

   * Do not move it, because evaluation may still require the **non-SFT** checkpoint.

3. Open `config/finetune_gpt2.py` and set `max_iters` to control the fine-tuning iterations.

Important:

* `iter_ft = max_iters - iter_pretrain`
* Example: if pre-training uses **5000** iters and you want **2000** SFT iters, set `max_iters = 7000`.

4. Run SFT:

```bash
torchrun --standalone --nproc_per_node=8 train.py config/finetune_gpt2.py
```

After fine-tuning, the SFT checkpoint will be saved under the `out_ft/` directory.

## Evaluation

Under the `test/` folder, there are three files. The first two JSON files are evaluation configs that you should edit to point to your newly generated evaluation datasets.

* `batch_config_example_no_ft.json`
  Evaluates **Completion-based ICL Logic QA (without SFT)** only.

* `batch_config_example.json`
  Evaluates **all other** query sets.

Make sure to update the file paths in these configs to match your generated evaluation files.

### Run evaluation (without SFT)

```bash
python test/batch_evaluate.py --out_dir out --config test/batch_config_example_no_ft.json
```

### Run evaluation (all other settings)

```bash
python test/batch_evaluate.py --config test/batch_config_example.json
```

## Evaluation Files Explained

Below is the mapping between evaluation filenames and their corresponding query types:

* `qa_completion_job_500x_template_10.txt`: Memorize QA (Job) **Reverse**

* `qa_completion_job_forward_500x_template_10.txt`: Memorize QA (Job) **Forward**

* `qa_completion_people_500x_template_10.txt`: Memorize QA (People) **Reverse**

* `qa_completion_people_forward_500x_template_10.txt`: Memorize QA (People) **Forward**

* `qa_inversion_forward_500x_template_10.txt`: Logic QA (Inversion) **Forward**

* `qa_inversion_reverse_500x_template_10.txt`: Logic QA (Inversion) **Reverse**

* `qa_symmetry_forward_500x_template_10.txt`: Logic QA (Symmetry) **Forward**

* `qa_symmetry_reverse_500x_template_10.txt`: Logic QA (Symmetry) **Reverse**

* `qa_in_context_inversion_300.txt`: Completion-based ICL Logic QA (Inversion)

* `qa_in_context_symmetry_300.txt`: Completion-based ICL Logic QA (Symmetry)

* `qa_in_context_inversion_qa_format_forward_300.txt`: QA-based ICL Logic QA (Inversion) **Forward**

* `qa_in_context_inversion_qa_format_Reverse_300.txt`: QA-based ICL Logic QA (Inversion) **Reverse**

* `qa_in_context_symmetry_qa_format_forward_300.txt`: QA-based ICL Logic QA (Symmetry) **Forward**

* `qa_in_context_symmetry_qa_format_Reverse_300.txt`: QA-based ICL Logic QA (Symmetry) **Reverse**

