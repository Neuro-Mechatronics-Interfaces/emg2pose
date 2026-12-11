"""Review one trial's recorded 3D landmarks and palm axes in a private offline HTML.
No imputation; unobserved points/bones disappear. Units are the recording's coordinate units.
"""
import argparse,os
from pathlib import Path
import numpy as np
from audit_reconstruct_landmarks_orientation import BONES

def main():
    import plotly.graph_objects as go
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--results-root',default=os.getenv('RESULTS_ROOT'));a.add_argument('--subject',default='sub-001');a.add_argument('--session',default='ses-008');a.add_argument('--hand-slot',type=int,choices=(0,1),default=0);a.add_argument('--trial',required=True);a.add_argument('--stride',type=int,default=2);args=a.parse_args()
    if not args.results_root or args.stride<1:a.error('provide root and positive stride')
    p=Path(args.results_root)/'processed'/f'{args.subject}_{args.session}_run-001_landmark_orientation_slot{args.hand_slot}.npz';out=p.with_name(p.stem+f'_trial_{args.trial}.html')
    if not args.trial.isalnum() or out.exists():a.error('invalid trial or existing output')
    with np.load(p,allow_pickle=False) as d:
        ix=np.flatnonzero(d['trial_id'].astype(str)==args.trial)[::args.stride]
        if not len(ix):a.error('unknown trial')
        lm=d['landmarks'][ix].copy();lm[~d['landmark_valid'][ix]]=np.nan; r=d['palm_rotation_matrix'][ix];pv=d['palm_orientation_valid'][ix]; t=d['time'][ix]; title=f"Trial {args.trial} | {d['orientation'][ix[0]]} | {d['gesture'][ix[0]]}"
    finite=lm[np.isfinite(lm).all(axis=2)]
    if not len(finite):a.error('no valid landmarks')
    lo=np.percentile(finite,0,axis=0);hi=np.percentile(finite,100,axis=0);pad=max(float(np.max(hi-lo))*.1,1e-6);span=float(np.max(hi-lo))+2*pad;mid=(lo+hi)/2
    def traces(i):
        x=lm[i]; pts=[]
        for aa,bb in BONES:
            if np.isfinite(x[[aa,bb]]).all():pts.extend([x[aa],x[bb],[np.nan]*3])
        pts=np.asarray(pts).reshape(-1,3);tr=[go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='lines',name='Observed bones',line=dict(width=5,color='#64748b')),go.Scatter3d(x=x[:,0],y=x[:,1],z=x[:,2],text=[str(k) for k in range(21)],mode='markers+text',name='Landmarks',marker=dict(size=4,color='#168b80'))]
        for j,color in enumerate(['#c14f42','#26895c','#4775b4']):
            points=np.array([x[0],x[0]+r[i,:,j]*span*.15]) if pv[i] and np.isfinite(x[0]).all() else np.full((2,3),np.nan)
            tr.append(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='lines',name=['Distal','Radial','Normal'][j],line=dict(color=color,width=7)))
        return tr
    f=go.Figure(data=traces(0),frames=[go.Frame(name=str(i),data=traces(i)) for i in range(len(t))]);f.update_layout(title=title+' — recorded landmarks, not anatomical IK',scene=dict(aspectmode='cube',**{ax+'axis':dict(range=[float(mid[i]-span/2),float(mid[i]+span/2)],title=ax+' (source units)') for i,ax in enumerate('xyz')}),updatemenus=[dict(type='buttons',buttons=[dict(label='Play',method='animate',args=[None,dict(frame=dict(duration=max(20,int(np.median(np.diff(t))*1000)) if len(t)>1 else 40,redraw=True),fromcurrent=True,transition=dict(duration=0))]),dict(label='Pause',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0),transition=dict(duration=0))])])],sliders=[dict(steps=[dict(label=f'{v:.3f}',method='animate',args=[[str(i)],dict(mode='immediate',frame=dict(duration=0,redraw=True),transition=dict(duration=0))]) for i,v in enumerate(t)],currentvalue=dict(prefix='XDF time: '))]);f.write_html(out,include_plotlyjs=True,auto_open=False);print(out)
if __name__=='__main__':main()
