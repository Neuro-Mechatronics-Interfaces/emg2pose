"""Optional MuJoCo adapter; requires local, licensed MJCF and mujoco runtime.
Export curated body-local belly annotations through model kinematics, NOT tendon-to-belly inference.
"""
from pathlib import Path
import json
import numpy as np
from .anatomy import transform_points,PolylinePrior
from .orientation import file_sha


def open_model(xml):
    try:import mujoco as mj
    except ImportError as exc:raise RuntimeError('Install optional MuJoCo dependency in local environment; no simulator installed') from exc
    return mj,mj.MjModel.from_xml_path(str(Path(xml).resolve()))


def inventory(xml):
    mj,m=open_model(xml)
    def names(kind,n):return [mj.mj_id2name(m,kind,i) for i in range(n)]
    return {'model_xml_sha256':file_sha(xml),'hash_scope':'top-level XML only; archive complete dependency tree separately','mujoco_version':mj.__version__,'nq':int(m.nq),'nv':int(m.nv),'nu':int(m.nu),'bodies':names(mj.mjtObj.mjOBJ_BODY,m.nbody),'joints':names(mj.mjtObj.mjOBJ_JOINT,m.njnt),'sites':names(mj.mjtObj.mjOBJ_SITE,m.nsite),'actuators':names(mj.mjtObj.mjOBJ_ACTUATOR,m.nu),'tendons':names(mj.mjtObj.mjOBJ_TENDON,m.ntendon),'note':'mechanical path inventory only; no electrical belly geometry inferred'}


def export_curated_prior(xml,config,output):
    """Given annotated belly vertices attached to named model bodies, sample at
    independently specified full qpos knots. Each knot includes an explicit
    model-world -> registered sleeve transform (m). Output coordinates in mm.
    Body motion is rigid: this does not reproduce muscle deformation/volume conduction.
    """
    cfg=json.loads(Path(config).read_text());out=Path(output)
    if out.exists():raise ValueError('output exists')
    if cfg.get('kind')!='curated_body_local_bellies' or cfg.get('units')!='m' or not cfg.get('frame') or not cfg.get('provenance') or not cfg.get('model_asset_revision'):raise ValueError('explicit body-local annotations, meters, revision, frame and provenance required')
    mj,m=open_model(xml);d=mj.MjData(m);ss=cfg['sources'];knots=cfg['knots'];poses=[];sources=[{'name':s['name'],'region':'muscle_belly','anatomical_provenance':s['anatomical_provenance'],'width_mm':s['width_mm'],'paths_mm':[]} for s in ss]
    for k in knots:
        q=np.asarray(k['qpos'],float)
        if q.shape!=(m.nq,) or not np.isfinite(q).all():raise ValueError('full finite qpos required for every independently calibrated knot')
        # Reject invalid quaternion states instead of normalizing silently.
        for j in range(m.njnt):
            adr=m.jnt_qposadr[j];typ=m.jnt_type[j]
            if typ in (mj.mjtJoint.mjJNT_BALL,mj.mjtJoint.mjJNT_FREE):
                start=adr+(3 if typ==mj.mjtJoint.mjJNT_FREE else 0)
                if not np.isclose(np.linalg.norm(q[start:start+4]),1,atol=1e-6):raise ValueError('nonunit model quaternion')
            if typ in (mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_SLIDE) and m.jnt_limited[j] and not m.jnt_range[j,0]<=q[adr]<=m.jnt_range[j,1]:raise ValueError('qpos outside joint range')
        mj.mj_resetData(m,d);d.qpos[:]=q;mj.mj_forward(m,d);poses.append(k['posture_deg'])
        for s,dest in zip(ss,sources):
            if s.get('region')!='muscle_belly' or not s.get('anatomical_provenance'):raise ValueError('curated belly region and provenance required')
            points=[]
            for v in s['vertices']:
                bid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,v['body'])
                if bid<0:raise ValueError('unknown body '+v['body'])
                points.append(transform_points([v['xyz_m']],d.xmat[bid].reshape(3,3),d.xpos[bid])[0])
            dest['paths_mm'].append((1000*transform_points(points,k['world_to_sleeve_rotation'],k['world_to_sleeve_translation_m'])).tolist())
    result={'kind':'curated_belly_polylines','units':'mm','frame':cfg['frame'],'provenance':cfg['provenance']+'; rigid body-local annotations, no muscle deformation','model_asset_revision':cfg['model_asset_revision'],'model_xml_sha256':file_sha(xml),'hash_scope':'top-level XML only; archive complete dependency tree separately','configuration_sha256':file_sha(config),'mujoco_version':mj.__version__,'posture_deg':poses,'sources':sources}
    # Validate before writing, including knot ordering and path shapes.
    PolylinePrior(tuple(s['name'] for s in sources),poses,tuple(s['paths_mm'] for s in sources),[s['width_mm'] for s in sources],result['frame'],result['provenance'])
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False));return result
