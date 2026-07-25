#!/usr/bin/env bash
# =============================================================================
#  ARR202601  端到端一键流水线  (run_pipeline.sh)
# -----------------------------------------------------------------------------
#  本脚本把 readme.md 里的全部手动步骤串成一条龙：
#     1) 合成数据生成 (synthetic_data_generation.py)
#     2) 预训练语料分词 -> train.bin / val.bin (prepare.py)
#     3) 预训练 (train.py + config/train_gpt2.py)           -> out/ckpt.pt
#     4) SFT 语料分词 -> train.bin / val.bin (prepare.py)
#     5) SFT 监督微调 (train.py + config/finetune_gpt2.py)  -> out_ft/ckpt.pt
#     6) 评测 (test/batch_evaluate.py，两套配置)
#
#  你只需要修改下面【用户参数】区域里的变量，然后运行：
#         bash run_pipeline.sh
#
#  也可以用环境变量临时覆盖任意参数，例如：
#         NPROC=4 PRETRAIN_ITERS=8000 bash run_pipeline.sh
#
#  只跑其中某些阶段（开关见下方 RUN_* 变量），例如只重新评测已经训练好的模型：
#         RUN_DATAGEN=false RUN_PRETRAIN=false RUN_SFT=false RUN_EVAL=true \
#         GEN_FOLDER=synthetic_data_forward_20000+500x10_20260106_015346 \
#         bash run_pipeline.sh
#
#  恢复被本脚本改动过的源文件（数据/配置脚本会被原地写入参数）：
#         bash run_pipeline.sh restore
# =============================================================================

set -euo pipefail

# 脚本所在目录 = ARR202601 根目录（所有命令都在这里执行）
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# =============================================================================
#  【用户参数】——这就是你需要自己设计 / 设置的全部参数
# =============================================================================

# ----------------------------------------------------------------------------
#  A. 运行环境
# ----------------------------------------------------------------------------
# 训练用的 conda 环境名（留空 = 用当前已激活的环境）。本机可选: GPT2 / attn_mask ...
CONDA_ENV="${CONDA_ENV:-}"
# python 解释器
PY="${PY:-python}"
# 用几张 GPU 跑分布式训练（对应 readme 里的 --nproc_per_node）
NPROC="${NPROC:-8}"
# 限定可见 GPU（留空=用全部）。例如 "0,1,2,3"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
# 是否启用 wandb 日志（false 时自动关闭，免去登录；true 需先 wandb login）
USE_WANDB="${USE_WANDB:-false}"

# ----------------------------------------------------------------------------
#  B. 合成数据规模  (对应 data/synthetic_data_generation.py 第 14~19 行)
# ----------------------------------------------------------------------------
# N = 训练样本数（论文里的 num_train_samples，examples_1_count）
N="${N:-20000}"
# K = 模板重复次数 / 改写句式数量（论文里的 num_templates，repeat_times）
K="${K:-10}"
# 每个“记忆/逻辑 QA”评测集的基础样本数（examples_2_count，一般固定 500）
EVAL_COUNT="${EVAL_COUNT:-500}"
# in-context（ICL）评测集样本数（qa_out_of_context_count，一般固定 300）
ICL_COUNT="${ICL_COUNT:-300}"

# ----------------------------------------------------------------------------
#  C. 预训练超参  (对应 config/train_gpt2.py)
# ----------------------------------------------------------------------------
N_LAYER="${N_LAYER:-12}"                 # transformer 层数
PRETRAIN_ITERS="${PRETRAIN_ITERS:-5000}" # 预训练迭代步数（建议为 EVAL_INTERVAL 的整数倍）
PRETRAIN_EVAL_INTERVAL="${PRETRAIN_EVAL_INTERVAL:-1000}"  # 每多少步评估+存盘
WARMUP_ITERS="${WARMUP_ITERS:-500}"      # 学习率 warmup 步数
LR_DECAY_ITERS="${LR_DECAY_ITERS:-$PRETRAIN_ITERS}"       # cosine 衰减到底的步数
BATCH_SIZE="${BATCH_SIZE:-12}"           # 每卡 micro-batch
BLOCK_SIZE="${BLOCK_SIZE:-1024}"         # 上下文长度
# 梯度累积总步数（train.py 内部会再 // NPROC，必须能被 NPROC 整除）
GRAD_ACCUM="${GRAD_ACCUM:-$((5 * NPROC))}"

# ----------------------------------------------------------------------------
#  D. SFT 微调超参  (对应 config/finetune_gpt2.py)
# ----------------------------------------------------------------------------
# 你想额外微调多少步。脚本会自动算出 finetune 的 max_iters = 预训练步数 + SFT_ITERS
# （readme 规则：iter_ft = max_iters - iter_pretrain）
SFT_ITERS="${SFT_ITERS:-2000}"
FT_WARMUP_ITERS="${FT_WARMUP_ITERS:-500}"
FT_LR="${FT_LR:-3e-5}"                   # SFT 阶段恒定学习率
FT_BATCH_SIZE="${FT_BATCH_SIZE:-1}"
FT_GRAD_ACCUM="${FT_GRAD_ACCUM:-$((4 * NPROC))}"  # 必须能被 NPROC 整除

# ----------------------------------------------------------------------------
#  E. 评测参数  (写进 test/*.json，供 test/batch_evaluate.py 使用)
# ----------------------------------------------------------------------------
EVAL_NUM_QUESTIONS="${EVAL_NUM_QUESTIONS:-3000}"  # 每个文件最多抽测多少题
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-500}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.8}"
EVAL_TOP_K="${EVAL_TOP_K:-100}"
EVAL_DTYPE="${EVAL_DTYPE:-bfloat16}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"

# ----------------------------------------------------------------------------
#  F. 阶段开关（想跳过某一步就设成 false）
# ----------------------------------------------------------------------------
RUN_DATAGEN="${RUN_DATAGEN:-true}"   # 生成合成数据
RUN_PRETRAIN="${RUN_PRETRAIN:-true}" # 分词 + 预训练
RUN_SFT="${RUN_SFT:-true}"           # 分词 + SFT
RUN_EVAL="${RUN_EVAL:-true}"         # 评测
# 若 RUN_DATAGEN=false，需在这里指定已存在的数据文件夹名（位于 data/ 下）。
# 留空则自动选取 data/ 下最新的 synthetic_data_forward_* 文件夹。
GEN_FOLDER="${GEN_FOLDER:-}"

# =============================================================================
#  以下为脚本逻辑，正常使用无需修改
# =============================================================================

DATA_DIR="$ROOT/data"
GEN_PY="$DATA_DIR/synthetic_data_generation.py"
PREP_PY="$DATA_DIR/prepare.py"
TRAIN_CFG="$ROOT/config/train_gpt2.py"
FT_CFG="$ROOT/config/finetune_gpt2.py"
LOG_DIR="$ROOT/pipeline_logs"
mkdir -p "$LOG_DIR"

banner() { echo; echo "============================================================"; echo ">>> $*"; echo "============================================================"; }
die()    { echo "ERROR: $*" >&2; exit 1; }

# ---- 原地修改源文件前先做一次性备份 (生成 *.orig) -----------------------------
backup_once() { local f="$1"; [ -f "${f}.orig" ] || cp "$f" "${f}.orig"; }

# ---- restore 子命令：把备份还原 ----------------------------------------------
if [ "${1:-}" = "restore" ]; then
  for f in "$GEN_PY" "$PREP_PY" "$TRAIN_CFG" "$FT_CFG"; do
    if [ -f "${f}.orig" ]; then cp "${f}.orig" "$f"; echo "restored $f"; fi
  done
  echo "Done. (备份文件 *.orig 已保留)"
  exit 0
fi

# ---- 把某个 python 文件里 `var = ...` 的赋值改成给定数值/表达式 --------------
# 用法: set_py_var <file> <var> <value>   （value 按字面写入等号右边）
set_py_var() {
  local file="$1" var="$2" val="$3"
  grep -qE "^[[:space:]]*${var}[[:space:]]*=" "$file" \
    || die "在 $file 里找不到变量 ${var}"
  # 用 | 作分隔符，避免与路径里的 / 冲突
  sed -i -E "s|^([[:space:]]*)${var}[[:space:]]*=.*|\1${var} = ${val}|" "$file"
}

# ---- 激活 conda 环境（可选）--------------------------------------------------
if [ -n "$CONDA_ENV" ]; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  echo "conda env: $CONDA_ENV"
fi
[ -n "$CUDA_VISIBLE_DEVICES" ] && export CUDA_VISIBLE_DEVICES
if [ "$USE_WANDB" != "true" ]; then export WANDB_MODE=disabled; fi

# 分布式启动器（torchrun 等价物，跟随当前 python 环境，最稳妥）
TORCHRUN=( "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" )

# 各阶段产物的确定性文件名（与 synthetic_data_generation.py 完全一致）
PRETRAIN_CORPUS="synthetic_logic_mixed_${N}+${EVAL_COUNT}x_template_${K}.txt"
SFT_CORPUS="ft_qa_pair_data_${N}x_template_${K}.txt"

# 预训练实际存盘到的 iter（= 不大于 PRETRAIN_ITERS 的最大 EVAL_INTERVAL 整数倍）
PRETRAIN_SAVED=$(( PRETRAIN_ITERS - (PRETRAIN_ITERS % PRETRAIN_EVAL_INTERVAL) ))
[ "$PRETRAIN_SAVED" -gt 0 ] || die "PRETRAIN_ITERS($PRETRAIN_ITERS) 必须 >= PRETRAIN_EVAL_INTERVAL($PRETRAIN_EVAL_INTERVAL)，否则不会存盘"
# SFT 的 max_iters = 预训练已存盘步数 + 你想要的 SFT 步数
FT_MAX_ITERS=$(( PRETRAIN_SAVED + SFT_ITERS ))

# 整除性检查
[ $(( GRAD_ACCUM % NPROC )) -eq 0 ]    || die "GRAD_ACCUM($GRAD_ACCUM) 必须能被 NPROC($NPROC) 整除"
[ $(( FT_GRAD_ACCUM % NPROC )) -eq 0 ] || die "FT_GRAD_ACCUM($FT_GRAD_ACCUM) 必须能被 NPROC($NPROC) 整除"

banner "参数确认"
cat <<EOF
  环境        : NPROC=$NPROC  CONDA_ENV='${CONDA_ENV:-<current>}'  wandb=$USE_WANDB
  数据规模    : N=$N  K=$K  EVAL_COUNT=$EVAL_COUNT  ICL_COUNT=$ICL_COUNT
  预训练      : n_layer=$N_LAYER  iters=$PRETRAIN_ITERS (存盘@$PRETRAIN_SAVED)  warmup=$WARMUP_ITERS
                batch=$BATCH_SIZE  block=$BLOCK_SIZE  grad_accum=$GRAD_ACCUM  lr_decay=$LR_DECAY_ITERS
  SFT         : +$SFT_ITERS 步  => finetune max_iters=$FT_MAX_ITERS  lr=$FT_LR
                batch=$FT_BATCH_SIZE  grad_accum=$FT_GRAD_ACCUM  warmup=$FT_WARMUP_ITERS
  阶段开关    : datagen=$RUN_DATAGEN  pretrain=$RUN_PRETRAIN  sft=$RUN_SFT  eval=$RUN_EVAL
  预训练语料  : $PRETRAIN_CORPUS
  SFT 语料    : $SFT_CORPUS
EOF

# =============================================================================
#  阶段 1：合成数据生成
# =============================================================================
if [ "$RUN_DATAGEN" = "true" ]; then
  banner "阶段 1/6：生成合成数据"
  backup_once "$GEN_PY"
  set_py_var "$GEN_PY" "examples_1_count"        "$N"
  set_py_var "$GEN_PY" "repeat_times"            "$K"
  set_py_var "$GEN_PY" "examples_2_count"        "$EVAL_COUNT"
  set_py_var "$GEN_PY" "qa_out_of_context_count" "$ICL_COUNT"

  # 在 data/ 目录里运行（生成的文件夹会建在 data/ 下面）
  ( cd "$DATA_DIR" && "$PY" synthetic_data_generation.py ) \
      | tee "$LOG_DIR/01_datagen.log"

  # 从日志里抓取脚本打印出来的文件夹名
  GEN_FOLDER=$(grep -oE 'saved to folder: .*' "$LOG_DIR/01_datagen.log" | tail -1 | sed 's/.*folder: //') || true
fi

# 若仍未确定数据文件夹（跳过了 datagen，或抓取失败），自动选最新的
if [ -z "$GEN_FOLDER" ]; then
  GEN_FOLDER=$(ls -dt "$DATA_DIR"/synthetic_data_forward_*/ 2>/dev/null | head -1 | xargs -r basename) || true
fi
[ -n "$GEN_FOLDER" ] || die "找不到合成数据文件夹，请设置 GEN_FOLDER 或先运行 RUN_DATAGEN=true"
GEN_PATH="$DATA_DIR/$GEN_FOLDER"
[ -d "$GEN_PATH" ] || die "数据文件夹不存在: $GEN_PATH"
echo "使用数据文件夹: $GEN_PATH"

# =============================================================================
#  阶段 2 + 3：预训练语料分词  &  预训练
# =============================================================================
if [ "$RUN_PRETRAIN" = "true" ]; then
  banner "阶段 2/6：分词预训练语料 -> data/train.bin, data/val.bin"
  [ -f "$GEN_PATH/$PRETRAIN_CORPUS" ] || die "预训练语料不存在: $GEN_PATH/$PRETRAIN_CORPUS"
  backup_once "$PREP_PY"
  # 让 prepare.py 指向预训练语料（用绝对路径，省去拷贝文件）
  sed -i -E "s|^([[:space:]]*)data_file = .*|\1data_file = \"$GEN_PATH/$PRETRAIN_CORPUS\"|" "$PREP_PY"
  "$PY" "$PREP_PY" | tee "$LOG_DIR/02_tokenize_pretrain.log"

  banner "阶段 3/6：预训练 (out/ckpt.pt)"
  backup_once "$TRAIN_CFG"
  set_py_var "$TRAIN_CFG" "n_layer"                     "$N_LAYER"
  set_py_var "$TRAIN_CFG" "max_iters"                   "$PRETRAIN_ITERS"
  set_py_var "$TRAIN_CFG" "eval_interval"               "$PRETRAIN_EVAL_INTERVAL"
  set_py_var "$TRAIN_CFG" "warmup_iters"                "$WARMUP_ITERS"
  set_py_var "$TRAIN_CFG" "lr_decay_iters"              "$LR_DECAY_ITERS"
  set_py_var "$TRAIN_CFG" "batch_size"                  "$BATCH_SIZE"
  set_py_var "$TRAIN_CFG" "block_size"                  "$BLOCK_SIZE"
  set_py_var "$TRAIN_CFG" "gradient_accumulation_steps" "$GRAD_ACCUM"
  set_py_var "$TRAIN_CFG" "wandb_log"                   "$([ "$USE_WANDB" = "true" ] && echo True || echo False)"
  set_py_var "$TRAIN_CFG" "wandb_run_name"              "'gpt2_N-${N}_K-${K}_iter${PRETRAIN_ITERS}_warm${WARMUP_ITERS}_layer${N_LAYER}'"

  "${TORCHRUN[@]}" train.py config/train_gpt2.py | tee "$LOG_DIR/03_pretrain.log"
  [ -f "$ROOT/out/ckpt.pt" ] || die "预训练结束但未找到 out/ckpt.pt"
fi

# =============================================================================
#  阶段 4 + 5：SFT 语料分词  &  SFT 微调
# =============================================================================
if [ "$RUN_SFT" = "true" ]; then
  banner "阶段 4/6：分词 SFT 语料 -> data/train.bin, data/val.bin"
  [ -f "$GEN_PATH/$SFT_CORPUS" ] || die "SFT 语料不存在: $GEN_PATH/$SFT_CORPUS"
  backup_once "$PREP_PY"
  sed -i -E "s|^([[:space:]]*)data_file = .*|\1data_file = \"$GEN_PATH/$SFT_CORPUS\"|" "$PREP_PY"
  "$PY" "$PREP_PY" | tee "$LOG_DIR/04_tokenize_sft.log"

  banner "阶段 5/6：SFT 微调 (out_ft/ckpt.pt)"
  [ -f "$ROOT/out/ckpt.pt" ] || die "缺少预训练检查点 out/ckpt.pt（请先跑预训练）"
  mkdir -p "$ROOT/out_ft"
  cp -f "$ROOT/out/ckpt.pt" "$ROOT/out_ft/ckpt.pt"   # 复制（不是移动！评测无 SFT 模型时还要用 out/）

  backup_once "$FT_CFG"
  set_py_var "$FT_CFG" "max_iters"                   "$FT_MAX_ITERS"
  set_py_var "$FT_CFG" "warmup_iters"                "$FT_WARMUP_ITERS"
  set_py_var "$FT_CFG" "learning_rate"               "$FT_LR"
  set_py_var "$FT_CFG" "batch_size"                  "$FT_BATCH_SIZE"
  set_py_var "$FT_CFG" "gradient_accumulation_steps" "$FT_GRAD_ACCUM"
  set_py_var "$FT_CFG" "wandb_log"                   "$([ "$USE_WANDB" = "true" ] && echo True || echo False)"
  set_py_var "$FT_CFG" "wandb_run_name"              "'ft-N-${N}_K-${K}_preiter${PRETRAIN_SAVED}_ft${SFT_ITERS}_layer${N_LAYER}'"

  "${TORCHRUN[@]}" train.py config/finetune_gpt2.py | tee "$LOG_DIR/05_sft.log"
  [ -f "$ROOT/out_ft/ckpt.pt" ] || die "SFT 结束但未找到 out_ft/ckpt.pt"
fi

# =============================================================================
#  阶段 6：评测
# =============================================================================
if [ "$RUN_EVAL" = "true" ]; then
  banner "阶段 6/6：评测"

  rel="data/$GEN_FOLDER"   # 评测时工作目录在 ROOT，用相对路径

  # 生成一个 JSON 配置（参数区块统一）
  write_cfg() {  # $1=输出json  $2=out_dir  之后是若干个文件名
    local out="$1" odir="$2"; shift 2
    { echo '{'; echo '  "test_files": ['
      local first=1
      for fn in "$@"; do
        [ -f "$GEN_PATH/$fn" ] || { echo "  (跳过不存在的评测文件: $fn)" >&2; continue; }
        [ $first -eq 1 ] && first=0 || echo ','
        printf '    "%s/%s"' "$rel" "$fn"
      done
      echo; echo '  ],'
      echo '  "parameters": {'
      echo "    \"num_questions\": $EVAL_NUM_QUESTIONS,"
      echo "    \"max_new_tokens\": $EVAL_MAX_NEW_TOKENS,"
      echo "    \"temperature\": $EVAL_TEMPERATURE,"
      echo "    \"top_k\": $EVAL_TOP_K,"
      echo '    "init_from": "resume",'
      echo "    \"out_dir\": \"$odir\","
      echo "    \"device\": \"$EVAL_DEVICE\","
      echo "    \"dtype\": \"$EVAL_DTYPE\""
      echo '  }'; echo '}'
    } > "$out"
  }

  # —— 无需 SFT 的 ICL 补全式评测（用预训练模型 out/）——
  write_cfg "$ROOT/test/batch_config_example_no_ft.json" "out" \
    "qa_in_context_inversion_${ICL_COUNT}.txt" \
    "qa_in_context_symmetry_${ICL_COUNT}.txt"

  # —— 其余全部评测（用 SFT 模型 out_ft/）——
  #    注意：以下文件名严格按 synthetic_data_generation.py 实际产出来写
  #    （readme 里 qa_symmetry_forward 漏了下划线、qa_format_Reverse 大小写，均以实际为准）
  write_cfg "$ROOT/test/batch_config_example.json" "out_ft" \
    "qa_completion_people_${EVAL_COUNT}x_template_${K}.txt" \
    "qa_completion_people_forward_${EVAL_COUNT}x_template_${K}.txt" \
    "qa_completion_job_${EVAL_COUNT}x_template_${K}.txt" \
    "qa_completion_job_forward_${EVAL_COUNT}x_template_${K}.txt" \
    "qa_inversion_forward_${EVAL_COUNT}x_template_${K}.txt" \
    "qa_inversion_reverse_${EVAL_COUNT}x_template_${K}.txt" \
    "qa_symmetry_forward${EVAL_COUNT}x_template_${K}.txt" \
    "qa_symmetry_reverse_${EVAL_COUNT}x_template_${K}.txt" \
    "qa_in_context_inversion_qa_format_forward_${ICL_COUNT}.txt" \
    "qa_in_context_inversion_qa_format_reverse_${ICL_COUNT}.txt" \
    "qa_in_context_symmetry_qa_format_forward_${ICL_COUNT}.txt" \
    "qa_in_context_symmetry_qa_format_reverse_${ICL_COUNT}.txt"

  # batch_evaluate.py 有交互确认(Start now? / Continue?)，用 yes 自动回 y。
  # 关闭 pipefail，避免 yes 收到 SIGPIPE 影响返回码。
  banner "评测 A：无 SFT（ICL 补全，模型 out/）"
  ( set +o pipefail; yes | "$PY" test/batch_evaluate.py --out_dir out \
      --config test/batch_config_example_no_ft.json ) | tee "$LOG_DIR/06a_eval_no_ft.log"

  banner "评测 B：其余全部（模型 out_ft/）"
  ( set +o pipefail; yes | "$PY" test/batch_evaluate.py \
      --config test/batch_config_example.json ) | tee "$LOG_DIR/06b_eval_ft.log"
fi

banner "全部完成 ✅"
cat <<EOF
  预训练检查点 : out/ckpt.pt
  SFT 检查点   : out_ft/ckpt.pt
  数据文件夹   : $GEN_PATH
  评测结果汇总 : batch_evaluation_results/   (batch_summary_*.txt / batch_results_*.json)
  逐题日志     : evaluation_logs/
  本次流水线日志: $LOG_DIR/
  还原被改动的源文件: bash run_pipeline.sh restore
EOF
