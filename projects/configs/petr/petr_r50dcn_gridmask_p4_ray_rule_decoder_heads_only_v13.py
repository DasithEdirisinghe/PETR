"""V13: continue completed V11 epoch 1 through four TOTAL fine-tuning epochs.

Inherits V11 rules, losses, freeze policy and global batch 8. Restores model,
optimizer and counters from V11 epoch_1.pth; runs epochs 2, 3 and 4. Extends the
inherited cosine schedule to max_epochs=4 (not four additional epochs).
Separate outputs preserve the completed one-epoch experiment. This continuation
is not equivalent to training from scratch with a four-epoch schedule.
"""
_base_ = ['./petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v11.py']

load_from = None
resume_from = 'results/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v11/epoch_1.pth'
total_epochs = 4
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
evaluation = dict(interval=1)
checkpoint_config = dict(interval=1)
work_dir = 'results/petr_r50dcn_gridmask_p4_ray_rule_decoder_heads_only_v13'
