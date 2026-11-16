#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${DATA_DIR:?Set DATA_DIR to a directory containing train.csv and val.csv}"
NPROC="${NPROC:-1}"
OUT_DIR="${OUT_DIR:-outputs/muad}"
exec torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" run_pretrain.py \
  --path_to_data_dir "$DATA_DIR" --output_dir "$OUT_DIR" --log_dir "$OUT_DIR/tensorboard" \
  --model mae_vit_large_patch16 --batch_size 4 --epochs 100 --accum_iter 1 \
  --lr 0.00005 --warmup_epochs 5 --weight_decay 0.05 --clip_grad 0.02 \
  --mask_ratio 0.7 --num_frames 16 --sampling_rate 4 --repeat_aug 1 \
  --decoder_embed_dim 1024 --decoder_depth 8 --decoder_num_heads 16 \
  --t_patch_size 2 --pred_t_dim 8 --timeseries_sz 200 --num_time_points_seg 20 \
  --uniencoder_depth 2 --contrastive_weight 2.0 --seed 0 --num_workers 4 --fp32 "$@"
