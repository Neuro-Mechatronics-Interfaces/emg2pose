"""Real optional dependency smoke test. Skip explicitly if not installed."""
import json
import numpy as np
import pytest


def test_real_mujoco_geometry_bridge(tmp_path):
    pytest.importorskip('mujoco',reason='optional simulator runtime not installed')
    from emg2hand.mujoco_bridge import inventory,export_curated_prior
    xml=tmp_path/'fixture.xml';xml.write_text('''<mujoco><worldbody><body name="bone"><joint name="rotation" type="hinge" axis="0 0 1"/><geom type="sphere" size=".01" mass=".1"/></body></worldbody></mujoco>''')
    assert inventory(xml)['nq']==1
    k=lambda angle:{'posture_deg':angle,'qpos':[np.radians(angle)],'world_to_sleeve_rotation':np.eye(3).tolist(),'world_to_sleeve_translation_m':[0,0,0]}
    cfg={'kind':'curated_body_local_bellies','units':'m','frame':'fixture','provenance':'synthetic','model_asset_revision':'fixture','sources':[{'name':'test','region':'muscle_belly','anatomical_provenance':'synthetic','width_mm':10,'vertices':[{'body':'bone','xyz_m':[.01,0,0]},{'body':'bone','xyz_m':[.01,0,.02]}]}],'knots':[k(0),k(90)]}
    conf=tmp_path/'config.json';conf.write_text(json.dumps(cfg));out=export_curated_prior(xml,conf,tmp_path/'out.json');np.testing.assert_allclose(out['sources'][0]['paths_mm'],[[[10,0,0],[10,0,20]],[[0,10,0],[0,10,20]]],atol=1e-6)
