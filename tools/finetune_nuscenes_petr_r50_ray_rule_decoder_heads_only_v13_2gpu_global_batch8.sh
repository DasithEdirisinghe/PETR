#!/usr/bin/env bash
# Run inside an allocation with two GPUs; 4 frames/GPU, resume epoch 1 through epoch 4 total.
set -euo pipefail
if [[ "${CONDA_DEFAULT_ENV:-}" != "petr" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate petr
fi

PETR_DIR=${PETR_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$PETR_DIR"
export PYTHONPATH="$PETR_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

CONFIG=projects/configs/petr/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v13.py
CHECKPOINT=results/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v11/epoch_1.pth
OUTPUT_DIR=results/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v13
SEED=${SEED:-0}
PORT=${PORT:-29561}

test -f "$CONFIG"
test -f "$CHECKPOINT"
test -f ckpts/resnet50_msra-5891d200.pth
test -f data/nuscenes/nuscenes_infos_temporal_train.pkl
test -f data/nuscenes/nuscenes_infos_temporal_val.pkl
test -d data/nuscenes/samples
test -d data/nuscenes/v1.0-trainval
test -f ../mmdetection3d/configs/_base_/datasets/nus-3d.py

echo "PBS job: ${PBS_JOBID:-unknown}"
echo "Config: $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $OUTPUT_DIR"
echo "Batch: 2 A100 GPUs x 4 samples/GPU = global batch size 8"
echo "Rule V3: original HM (no refinement), ray regression, all-negative listwise ranking; resume epochs 2-4"
nvidia-smi

# Verify inherited settings in the actual V13 config.
python - "$CONFIG" <<'PYCONFIG'
import sys
from mmcv import Config
cfg = Config.fromfile(sys.argv[1])
rule = cfg.model.pts_bbox_head.rule_v3_cfg
assert rule.enable_refinement is False
assert rule.ranking_positive_mode == 'all_assigned'
assert rule.ranking_negative_mode == 'all_unmatched'
assert rule.enable_ray and rule.enable_ranking and rule.cross_gpu
assert rule.ranking_mode == 'listwise' and rule.hard_negative_max == 0
assert cfg.runner.max_epochs == 4 and cfg.data.samples_per_gpu == 4
assert cfg.resume_from.endswith('v11/epoch_1.pth')
assert cfg.get('load_from') is None
assert cfg.lr_config.policy == 'CosineAnnealing'
assert cfg.evaluation.interval == cfg.checkpoint_config.interval == 1
import torch
checkpoint = torch.load(cfg.resume_from, map_location='cpu')
assert checkpoint['meta']['epoch'] == 1, 'Expected completed epoch 1 checkpoint'
assert checkpoint['meta']['iter'] > 0
assert 'optimizer' in checkpoint, 'Optimizer state is required for resume'
assert torch.cuda.device_count() >= 2, 'Two visible GPUs required'
print('Resume counters:', checkpoint['meta']['epoch'], checkpoint['meta']['iter'])
del checkpoint
print('PASS: V13 continuation of V11 assignment-only ranking, all positives and unmatched negatives, resume to four total epochs, 4 frames/GPU')
PYCONFIG

# Stop on failed supervision or distributed-normalization checks before training.
python -u experiments/nuscnes_exp/pedestrian_neighbor_trace/test_rule_v3_smoke.py
python -u experiments/nuscnes_exp/pedestrian_neighbor_trace/test_rule_v3_ranking.py
python -u experiments/nuscnes_exp/pedestrian_neighbor_trace/test_rule_v3_distributed.py

mkdir -p "$OUTPUT_DIR"
PORT="$PORT" bash tools/dist_train.sh \
    "$CONFIG" 2 --work-dir "$OUTPUT_DIR" --seed "$SEED"
