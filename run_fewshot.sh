#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=${1:?}
LABELS_FILE=${2:?}
SAVE_DIR=${3:-checkpoints}
EPOCHS=${4:-100}
HEAD_EPOCHS=${5:-10}
VAL_EVERY=${6:-5}
VAL_BATCH=${7:-64}
BATCH=${8:-32}
IMG_SIZE=${9:-224}
BASE=${10:-efficientnet_b0}

if [ -f "$SAVE_DIR/best.pt" ]; then
  python3 train_crop_fewshot_torch_opt.py \
    --data-dir "$DATA_DIR" \
    --labels-file "$LABELS_FILE" \
    --classes 61 --k 10 --val-per-class 5 \
    --img-size "$IMG_SIZE" --batch "$BATCH" \
    --epochs "$EPOCHS" --base "$BASE" \
    --val-rest --head-epochs "$HEAD_EPOCHS" --unfreeze-top 30 \
    --aug-strong --cutmix-alpha 0.2 \
    --val-every "$VAL_EVERY" --workers 2 --persistent-workers --prefetch-factor 2 \
    --val-batch "$VAL_BATCH" --save-dir "$SAVE_DIR" \
    --load-model "$SAVE_DIR/best.pt" --resume-optimizer --resume-phase auto
else
  python3 train_crop_fewshot_torch_opt.py \
    --data-dir "$DATA_DIR" \
    --labels-file "$LABELS_FILE" \
    --classes 61 --k 10 --val-per-class 5 \
    --img-size "$IMG_SIZE" --batch "$BATCH" \
    --epochs "$EPOCHS" --base "$BASE" \
    --val-rest --head-epochs "$HEAD_EPOCHS" --unfreeze-top 30 \
    --aug-strong --cutmix-alpha 0.2 \
    --val-every "$VAL_EVERY" --workers 2 --persistent-workers --prefetch-factor 2 \
    --val-batch "$VAL_BATCH" --save-dir "$SAVE_DIR"
fi

python3 - "$SAVE_DIR/best.pt" <<'PY'
import sys,os,torch
p=sys.argv[1]
if os.path.isfile(p):
 ck=torch.load(p,map_location='cpu')
 print(f"best val acc: {ck.get('val_acc')}")
else:
 print("best checkpoint not found")
PY