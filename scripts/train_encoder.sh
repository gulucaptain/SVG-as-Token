#!/bin/bash
# Train the encoder in three stages. usage: train_encoder.sh c2|c3|c5
#   c2  LoRA r128 from the released Unlimited-SVG, 2 epochs, ground-truth pairs repeated twice (3 GPUs x 128)
#   c3  from c2, 1 epoch over the larger set (4 GPUs x 128)
#   c5  from c3, half an epoch with LoRA r32 on CLIP-L and the projector as well (3 GPUs x 64 x 3)
# Each stage starts from the released LoRA of the one before; set INIT to use your own.
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-data}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
case $1 in
  c2) GPUS=${GPUS:-3}; ARGS=(--data "$DATA/encoder_c2" --batch 128 --epochs 2 --lr 2e-4 ${INIT:+--init "$INIT"}) ;;
  c3) GPUS=${GPUS:-4}; ARGS=(--data "$DATA/encoder_c3" --batch 128 --epochs 1 --lr 1e-4
                             --init "${INIT:-encoder/lora_c2.safetensors}") ;;
  c5) GPUS=${GPUS:-3}; ARGS=(--data "$DATA/encoder_c3" --batch 64 --accum 3 --epochs 0.5 --lr 5e-5 --vision-rank 32
                             --init "${INIT:-encoder/lora_c3.safetensors}") ;;
  *) echo "usage: $0 c2|c3|c5"; exit 1 ;;
esac
torchrun --nproc_per_node "$GPUS" --master_port "${PORT:-29542}" -m svgtoken.encoder.train --rank 128 \
  --out "${OUT:-runs/encoder_$1}" "${ARGS[@]}"
