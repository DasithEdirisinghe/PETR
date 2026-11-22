"""Audit-only visibility attachment before training augmentation.

Annotation identity is resolved in original LiDAR coordinates, after dataset
filtering and before augmentation. No model or training config is modified.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def json_records(path):
    decoder = json.JSONDecoder()
    with Path(path).open() as handle:
        buffer, position, finished = '', 0, False
        while True:
            if len(buffer)-position < 65536 and not finished:
                chunk = handle.read(1024*1024)
                buffer = buffer[position:]+chunk
                position = 0
                finished = not chunk
            while position < len(buffer) and buffer[position] in ' \r\n\t,[]':
                position += 1
            if position == len(buffer):
                if finished: return
                continue
            try:
                record, end = decoder.raw_decode(buffer, position)
            except ValueError:
                if finished: raise
                chunk = handle.read(1024*1024)
                buffer = buffer[position:]+chunk
                position = 0
                finished = not chunk
                continue
            position = end
            yield record


def rotation(quaternion):
    w,x,y,z = np.asarray(quaternion,dtype=float)/np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


class AttachVisibility:
    def __init__(self, dataset, table_dir):
        self.infos = {x['token']:x for x in dataset.data_infos}
        self.annotations = defaultdict(list)
        print('Loading annotation visibility for training frames…',flush=True)
        for a in json_records(Path(table_dir)/'sample_annotation.json'):
            if a['sample_token'] in self.infos:
                self.annotations[a['sample_token']].append(
                    (a['token'],int(a['visibility_token']),a['translation']))

    def __call__(self, results):
        sample = results['sample_idx']
        info = self.infos[sample]
        annotations = self.annotations[sample]
        global_xyz = np.array([a[2] for a in annotations]).reshape(-1,3)
        lidar_xyz = ((global_xyz-np.asarray(info['ego2global_translation'])) @
                     rotation(info['ego2global_rotation'])-
                     np.asarray(info['lidar2ego_translation'])) @ rotation(info['lidar2ego_rotation'])
        centers = results['gt_bboxes_3d'].gravity_center.numpy()
        visibility, tokens = [], []
        for center in centers:
            distance = np.linalg.norm(lidar_xyz-center,axis=1)
            matches = np.flatnonzero(distance < .01)
            if len(matches)!=1:
                raise ValueError('Cannot uniquely resolve annotation visibility for {}: {} matches'.format(sample,len(matches)))
            token, level, _ = annotations[int(matches[0])]
            tokens.append(token); visibility.append(level)
        results['audit_gt_visibility'] = visibility
        results['audit_annotation_tokens'] = tokens
        return results


def attach_visibility(dataset, table_dir):
    transforms = dataset.pipeline.transforms
    # Name/range filters have run, while the GT centers are still in original
    # LiDAR coordinates. Subsequent image/BEV augmentation preserves GT order.
    index = next(i for i,t in enumerate(transforms) if type(t).__name__=='ResizeCropFlipImage')
    transforms.insert(index,AttachVisibility(dataset,table_dir))
    collector = next(t for t in transforms if type(t).__name__=='Collect3D')
    collector.meta_keys = tuple(collector.meta_keys)+('audit_gt_visibility','audit_annotation_tokens')


def select_cases(cases, limit):
    """Round-robin selection across assignment type and visibility strata."""
    groups = defaultdict(list)
    for case in cases:
        key = ('fallback' if case['category'].startswith('hm_fallback') else 'certified',case['visibility'])
        groups[key].append(case)
    chosen = []
    for index in range(max([len(x) for x in groups.values()] or [0])):
        for key in sorted(groups):
            if index < len(groups[key]): chosen.append(groups[key][index])
            if len(chosen)>=limit: return chosen
    return chosen
