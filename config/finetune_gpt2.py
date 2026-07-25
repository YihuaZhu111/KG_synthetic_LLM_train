import time


"""
ft:
python train.py config/finetune_gpt2.py
torchrun --standalone --nproc_per_node=8 train.py config/finetune_gpt2.py
"""

out_dir = 'out_ft'
eval_interval = 100
eval_iters = 40
wandb_log = True # feel free to turn on
wandb_project = 'owt_ft'
wandb_run_name = 'ft-N-20000_K-10_preiter5000_ft2000_warm500_layer12'

#dataset = 'kg_data'
init_from = 'resume' # this is the largest GPT-2 model


always_save_checkpoint = True

# the number of examples per iter:
# 1 batch_size * 32 grad_accum * 1024 tokens = 32,768 tokens/iter
# shakespeare has 301,966 tokens, so 1 epoch ~= 9.2 iters
# kg_data has 25million tokens, so 1 epoch ~= 781.25 iters

batch_size = 1
gradient_accumulation_steps = 32



max_iters = 1500



warmup_iters = 500

# finetune at constant LR
learning_rate = 3e-5
decay_lr = False
