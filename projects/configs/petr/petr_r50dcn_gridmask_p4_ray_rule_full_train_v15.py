"""V15: fresh 24-epoch PETR-R50 training with V13 supervision.

Compared with V14: disable Rule-4 refinement only. Original Hungarian matching
provides the shared targets for ordinary classification/box losses, ray loss
and class-wise cross-GPU listwise ranking on all assigned positives versus all
unmatched queries. Matches V11/V13 supervision, including both added weights
of 0.05 and supervision at every decoder layer.

Retains V14 full-model baseline trainability (including baseline BN freezing),
pretrained ResNet-50 initialization only, 2 GPUs x 4 frames, LR 2e-4, 24 planned
epochs, per-epoch diagnostics/evaluation/checkpoints. No fine-tuning checkpoint
or resume is configured. Separate V15 outputs preserve V14.
"""
_base_ = './petr_r50dcn_gridmask_p4_ray_rule_full_train_v14.py'

model = dict(pts_bbox_head=dict(rule_v3_cfg=dict(enable_refinement=False)))
load_from = None
resume_from = None
work_dir = 'results/petr_r50dcn_gridmask_p4_ray_rule_full_train_v15'
