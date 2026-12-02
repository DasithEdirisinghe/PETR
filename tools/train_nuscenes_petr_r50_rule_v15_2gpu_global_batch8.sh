#!/usr/bin/env bash
# Fresh full PETR training: two GPUs, four frames/GPU, 24 total epochs.
set -euo pipefail
PETR_DIR=${PETR_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$PETR_DIR"
if [[ "${CONDA_DEFAULT_ENV:-}" != "petr" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate petr
fi
export PYTHONPATH="$PETR_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
CONFIG=projects/configs/petr/petr_r50dcn_gridmask_p4_ray_rule_full_train_v15.py
OUTPUT_DIR=results/petr_r50dcn_gridmask_p4_ray_rule_full_train_v15
SEED=${SEED:-0}
PORT=${PORT:-29563}

test -f "$CONFIG"
test -f ckpts/resnet50_msra-5891d200.pth
test -f data/nuscenes/nuscenes_infos_temporal_train.pkl
test -f data/nuscenes/nuscenes_infos_temporal_val.pkl
test -d data/nuscenes/samples
test -d data/nuscenes/v1.0-trainval
test -f ../mmdetection3d/configs/_base_/datasets/nus-3d.py
python - "$CONFIG" <<'PYCONFIG'
import sys
import torch
from mmcv import Config
cfg=Config.fromfile(sys.argv[1]);rule=cfg.model.pts_bbox_head.rule_v3_cfg
assert cfg.load_from is None and cfg.resume_from is None
assert cfg.model.parameter_freeze_cfg is None
assert cfg.model.img_backbone.frozen_stages == -1
assert cfg.runner.max_epochs == 24 and cfg.data.samples_per_gpu == 4
assert cfg.optimizer.lr == 2e-4
assert rule.enable_refinement is False
assert rule.enable_ray and rule.enable_ranking
assert rule.ranking_positive_mode == 'all_assigned'
assert rule.ranking_negative_mode == 'all_unmatched'
assert rule.cross_gpu and rule.ranking_mode == 'listwise' and rule.hard_negative_max == 0
assert torch.cuda.device_count() >= 2, 'Two allocated GPUs required'
print('PASS: V15 fresh full-model training, exact V13 supervision, 24 epochs, 2 x 4 frames')
PYCONFIG
python -u experiments/nuscnes_exp/pedestrian_neighbor_trace/test_rule_v3_smoke.py
python -u experiments/nuscnes_exp/pedestrian_neighbor_trace/test_rule_v3_ranking.py
python -u experiments/nuscnes_exp/pedestrian_neighbor_trace/test_rule_v3_distributed.py
nvidia-smi
mkdir -p "$OUTPUT_DIR"
RESUME_ARGS=()
if [[ -n "${RESUME_FROM:-}" ]]; then
    test -f "$RESUME_FROM"
    RESUME_ARGS=(--resume-from "$RESUME_FROM")
    echo "Explicit continuation from: $RESUME_FROM"
else
    echo "Fresh detector; pretrained ResNet-50 only; V13 supervision from epoch 1"
fi
PORT="$PORT" bash tools/dist_train.sh "$CONFIG" 2 \
    --work-dir "$OUTPUT_DIR" --seed "$SEED" "${RESUME_ARGS[@]}" "$@"
