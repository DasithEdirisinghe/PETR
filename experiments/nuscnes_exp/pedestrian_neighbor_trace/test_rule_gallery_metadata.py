"""CPU checks for visibility alignment and gallery stratification (PETR env)."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rule_gallery_metadata import AttachVisibility, rotation, select_cases


def main():
    theta=.7
    quaternion=[np.cos(theta/2),0,0,np.sin(theta/2)]
    ego=rotation(quaternion)
    lidar=rotation([np.cos(.2),0,0,np.sin(.2)])
    raw=np.array([[3.,4.,2.],[8.,1.,1.]])
    t1=np.array([4.,-2.,.5]);t2=np.array([100.,20.,2.])
    global_xyz=(raw@lidar.T+t1)@ego.T+t2
    info=dict(token='frame',ego2global_rotation=quaternion,
              lidar2ego_rotation=[np.cos(.2),0,0,np.sin(.2)],
              lidar2ego_translation=t1,ego2global_translation=t2)
    with tempfile.TemporaryDirectory() as directory:
        annotations=[dict(sample_token='frame',token='a'+str(i),visibility_token=str(i+1),
                          translation=p.tolist()) for i,p in enumerate(global_xyz)]
        (Path(directory)/'sample_annotation.json').write_text(json.dumps(annotations))
        attach=AttachVisibility(SimpleNamespace(data_infos=[info]),directory)
        # Mimic name/range filtering retaining only the second original GT.
        center=SimpleNamespace(numpy=lambda:raw[1:])
        results=attach(dict(sample_idx='frame',gt_bboxes_3d=SimpleNamespace(gravity_center=center)))
        assert results['audit_gt_visibility']==[2]
        assert results['audit_annotation_tokens']==['a1']
    cases=[dict(category='certified_overlap',visibility=v) for v in [1,1,1,4]]
    cases += [dict(category='hm_fallback_zero_overlap',visibility=3)]
    selected=select_cases(cases,3)
    assert {(x['category'],x['visibility']) for x in selected}=={
        ('certified_overlap',1),('certified_overlap',4),('hm_fallback_zero_overlap',3)}
    print('PASS: visibility survives GT filtering with rotated/transformed coordinate systems; balanced case selection')


if __name__=='__main__':main()
