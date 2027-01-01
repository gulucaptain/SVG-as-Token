#!/bin/bash
# Train the decoder in two stages. usage: train_decoder.sh 1|2 [coarse|plain|blank] [seed]
#   stage 1  from SVG2Real (trained on full SVG traces), 750 steps on 24k photos with Mask2Former drafts
#   stage 2  from stage 1, 1000 steps on all drafts and COCO / ADE20K ground truth.
#            coarse: outline coarsening, the final decoder; plain: without coarsening; blank: without any region
# Global batch 80 (GPUS x BATCH). SPLIT > 1 fits smaller cards: a step still sees the same images.
# Paths: DATA (default data), see the README. A run that stopped continues from its last.pt.
set -e
cd "$(dirname "$0")/.."
STAGE=$1 REGIONS=${2:-coarse} SEED=${3:-0} DATA=${DATA:-data} GPUS=${GPUS:-4} BATCH=${BATCH:-20} SPLIT=${SPLIT:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
case $STAGE in
  1) OUT=${OUT:-runs/decoder_stage1}
     ARGS=(--init "${INIT:-decoder/svg2real.safetensors}" --drafts "$DATA/drafts_24k" --steps 750) ;;
  2) OUT=${OUT:-runs/decoder_${REGIONS}_s$SEED}
     ARGS=(--init "${INIT:-decoder/stage1.safetensors}" --drafts "$DATA/drafts" --extra-index "$DATA/gt/extra.parquet"
           --regions "$REGIONS" --steps 1000) ;;
  *) echo "usage: $0 1|2 [coarse|plain|blank] [seed]"; exit 1 ;;
esac
torchrun --nproc_per_node "$GPUS" --master_port "${PORT:-29541}" -m svgtoken.decoder.train --out "$OUT" --resume \
  --index "$DATA/index.parquet" --photos "$DATA/photos" --svgs "$DATA/svgs" "${ARGS[@]}" \
  --res 512 --batch "$BATCH" --split "$SPLIT" --seed "$SEED" --lr 1e-4 --lr-new 2.5e-4 --warmup 50
