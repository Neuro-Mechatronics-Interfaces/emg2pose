"""Compare bound-preserving smoothing against saved inverse recruitment, without refitting IK."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import biomechanics_phase as bio
import retarget_phase as rt

RUN='retarget__sub-001__ses-007+ses-006+ses-008__right__slot0__no__a75c19e03bf2'

def compare(saved,candidate):
    for key in ('source_index','time','trial_id'):
        if not np.array_equal(saved[key],candidate[key]):raise ValueError('unaligned dynamics rows: '+key)
    s,c=saved['solved'],candidate['solved'];common=s&c
    def median(d,k):
        x=d[k][common];return float(np.median(x)) if len(x) and np.isfinite(x).all() else None
    return dict(rows=len(s),baseline_solved=int(s.sum()),candidate_solved=int(c.sum()),common_solved=int(common.sum()),newly_solved=int((c&~s).sum()),lost_solved=int((s&~c).sum()),baseline_feasible=int(saved['feasible_candidate'].sum()),candidate_feasible=int(candidate['feasible_candidate'].sum()),common_baseline_feasible=int((common&saved['feasible_candidate']).sum()),common_candidate_feasible=int((common&candidate['feasible_candidate']).sum()),common_baseline_median_residual_Nm=median(saved,'finger_torque_residual_Nm'),common_candidate_median_residual_Nm=median(candidate,'finger_torque_residual_Nm'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',type=Path,required=True);p.add_argument('--run-id',required=True);a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',a.run_id):p.error('invalid run ID')
    results=a.project_root.resolve(strict=True)/'Results';source=results/'retarget_phase'/RUN;out=results/'dynamics_smoothing_audit'/a.run_id
    if not out.resolve().is_relative_to(results.resolve()):p.error('unsafe output')
    previous=json.loads((source/'summary.json').read_text(encoding='utf-8'));h=bio.Hand()
    if h.mj.__version__!='3.17.0':raise ValueError('model runtime differs from source experiment')
    mapping=json.loads((source/'mapping_candidate.json').read_text(encoding='utf-8'))
    if mapping['joint_names']!=h.joints or mapping['actuator_names']!=h.actuators or mapping['myo_sim_version']!=h.version:raise ValueError('model mismatch')
    out.mkdir(parents=True,exist_ok=False);report={}
    for ses,s in previous['sessions'].items():
        original=results/'processed'/f'sub-001_{ses}_run-001_landmark_orientation_slot0.npz'
        if hashlib.sha256(original.read_bytes()).hexdigest()!=s['source_sha256']:raise ValueError('original landmarks changed: '+ses)
        report[ses]={}
        for mode,e in s['expanded_modes'].items():
            if 'inverse_recruitment' not in e:continue
            folder=source/ses/mode;dest=out/ses/mode;dest.mkdir(parents=True)
            native=folder/'native_pilot.npz';baseline=folder/'inverse_recruitment.npz'
            with np.load(native,allow_pickle=False) as z:fit={k:z[k] for k in ('qpos_candidate_rad','digit_accepted')};idx,t,tr=(z[k] for k in ('source_index','time','trial_id'))
            with np.load(baseline,allow_pickle=False) as z:
                for key,x in [('source_index',idx),('time',t),('trial_id',tr)]:
                    if not np.array_equal(z[key],x):raise ValueError('native pilot and baseline mismatch')
                old=e['inverse_recruitment']
                if int(z['solved'].sum())!=old['solved_frames'] or int(z['feasible_candidate'].sum())!=old['feasible_candidate_frames']:raise ValueError('saved summary mismatch')
                new=rt.inverse_recruitment(h,fit,idx,t,tr,dest,smoothing='bounded_gaussian')
                with np.load(dest/'inverse_recruitment.npz',allow_pickle=False) as c:comparison=compare(z,c)
            entry=dict(baseline=old,candidate=new,comparison=comparison,native_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest());report[ses][mode]=entry;bio.write_json(dest/'comparison.json',entry);print(ses,mode,json.dumps(comparison),flush=True)
    bio.write_json(out/'summary.json',dict(source_run=RUN,model='myohand_r',sessions=report,note='Exploratory smoothing sensitivity on identical saved native-rate inputs. No IK recomputation, no threshold changes, no physical torque validation. More feasible frames alone does not prove improved motion accuracy.'))
    print(out/'summary.json',flush=True)

if __name__=='__main__':main()
