"""Deterministic orientation and curated-geometry audit. Synthetic fixtures only."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .orientation import Calibration, calibrate, sleeve_agreement
from .registration import RegisteredContacts
from .anatomy import PolylinePrior


def fixture(seed=52):
    rng=np.random.default_rng(seed)
    t=np.arange(0,12.0001,.05);moving=np.maximum(t-1.,0)
    truth=70*np.sin(moving*.95)
    par=Rotation.from_euler('xyz',np.c_[12*np.sin(moving*.6),15*np.sin(moving*.4),38*np.sin(moving*.7)],degrees=True)
    axis=np.array([0,0,1.]);mount=Rotation.from_euler('xyz',[35,-22,17],degrees=True)
    fore=par*Rotation.from_rotvec(np.radians(truth)[:,None]*axis[None,:])*mount
    # Simulate brief off-axis movement independently from twist.
    off=Rotation.from_rotvec(np.radians(np.where((t>8)&(t<8.5),38,0))[:,None]*np.array([[1.,0,0]]))
    f=(par*off*Rotation.from_rotvec(np.radians(truth)[:,None]*axis[None,:])*mount).as_quat()
    q2=(fore*Rotation.from_euler('xyz',[80,12,18],degrees=True)*Rotation.from_rotvec(np.radians(8*np.clip((t-7)/3,0,1))[:,None]*axis[None,:])).as_quat()
    # Simulated sensor dropout; same sample times across streams for clarity.
    f[(t>4.4)&(t<5.0)]=np.nan
    q2[(t>9)&(t<9.35)]=np.nan
    cfg=dict(axis_reference=(0,0,1),positive_sign=1,neutral_start=.1,neutral_end=.8,max_gap_s=.11,max_neutral_spread_deg=2,max_swing_deg=25,min_deg=-110,max_deg=110,frame='synthetic_sleeve',provenance='synthetic independently supplied axis')
    rel,audit=calibrate(t,f,t,Calibration(mode='upper_arm_reference',**cfg),parent_time=t,parent_q=par.as_quat())
    fixed,fa=calibrate(t,f,t,Calibration(mode='fixed_reference_estimate',**cfg))
    agreement=sleeve_agreement(t,f,t,q2,t,.1,.8,.11)
    # Arbitrary irregular contacts, curved abstract sources in mm, no anatomy claims.
    az=rng.uniform(-np.pi,np.pi,37);z=rng.uniform(-45,45,37);contacts=RegisteredContacts(tuple(f'DEMO-{i+1}' for i in range(len(z))),np.c_[32*np.cos(az),32*np.sin(az),z],cfg['frame'],'synthetic irregular contacts')
    knots=np.array([-90.,0.,90.]);paths=[]
    for theta,j,n in [(.2,0,4),(2.2,1,5),(-2.3,2,3)]:
        p=[]
        for ph in knots:
            zz=np.linspace(-35,35,n);ang=theta+.007*ph*(1 if j!=1 else -1)+.005*zz
            p.append(np.c_[(22+j)*np.cos(ang),(22+j)*np.sin(ang),zz])
        paths.append(np.array(p))
    prior=PolylinePrior(('Abstract A','Abstract B','Observation-only C'),knots,tuple(paths),[13,12,14],cfg['frame'],'synthetic curved source centerlines')
    common=rel['valid']&fixed['valid'];summary={'provenance':'synthetic only; shared clocks, known geometry and idealized rigid mount except declared deviations','samples':len(t),'relative_valid':int(rel['valid'].sum()),'fixed_valid':int(fixed['valid'].sum()),'common_valid':int(common.sum()),'relative_rmse_deg_on_common':float(np.sqrt(np.mean((rel['posture_deg'][common]-truth[common])**2))), 'fixed_rmse_deg_on_common':float(np.sqrt(np.mean((fixed['posture_deg'][common]-truth[common])**2))),'relative_audit':audit,'fixed_audit':fa}
    return t,truth,rel,fixed,agreement,contacts,prior,summary


def report(output):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from html import escape
    t,truth,rel,fixed,agree,c,p,summary=fixture()
    f=make_subplots(rows=3,cols=1,shared_xaxes=True,subplot_titles=['Twist relative to neutral','Off-axis swing and rejection threshold','Two sleeve sensors: relative change (not forearm angle)'],vertical_spacing=.08)
    for name,y in [('Known synthetic angle',truth),('Independent upper-arm reference',rel['posture_deg']),('Fixed-world estimate',fixed['posture_deg'])]:f.add_trace(go.Scatter(x=t,y=y,name=name,mode='lines',connectgaps=False),row=1,col=1)
    f.add_trace(go.Scatter(x=t,y=rel['swing_deg'],name='Relative swing',connectgaps=False),row=2,col=1);f.add_trace(go.Scatter(x=t,y=fixed['swing_deg'],name='Fixed-reference swing',connectgaps=False),row=2,col=1);f.add_hline(y=25,line_dash='dash',row=2,col=1)
    f.add_trace(go.Scatter(x=t,y=agree['relative_change_deg'],name='Same-sleeve disagreement',connectgaps=False),row=3,col=1)
    for row in range(1,4):f.update_yaxes(title_text='Degrees',row=row,col=1)
    f.update_xaxes(title_text='Time (s)',row=3,col=1);f.update_layout(template='plotly_white',height=780,legend={'orientation':'h','y':1.07},margin={'t':100})
    # Select a posture and source; render measured-like arbitrary contacts and computed sensitivity.
    g=go.Figure();labels=[];count=4
    for angle in (-90,-45,0,45,90):
        for j,name in enumerate(p.names):
            visible=len(labels)==0;labels.append(f'{angle:+}° · {name}');h=p.matrix(c,angle)
            g.add_trace(go.Scatter3d(x=c.xyz_mm[:,0],y=c.xyz_mm[:,1],z=c.xyz_mm[:,2],mode='markers',text=c.ids,name='Contacts',visible=visible,marker={'size':5,'color':h[:,j],'colorscale':'Viridis','cmin':0,'cmax':1,'showscale':True,'colorbar':{'title':'Sensitivity'}},hovertemplate='%{text}<br>[%{x:.1f}, %{y:.1f}, %{z:.1f}] mm<br>%{marker.color:.3f}<extra></extra>'))
            for k,path in enumerate(p.paths_at(angle)):
                g.add_trace(go.Scatter3d(x=path[:,0],y=path[:,1],z=path[:,2],name=p.names[k],mode='lines+markers',visible=visible,line={'width':8 if k==j else 3},opacity=1 if k==j else .45))
    g.update_layout(template='plotly_white',height=660,scene={'aspectmode':'data','xaxis_title':'X (mm)','yaxis_title':'Y (mm)','zaxis_title':'Axial Z (mm)'},updatemenus=[{'buttons':[{'label':l,'method':'update','args':[{'visible':[i//count==k for i in range(len(g.data))]}]} for k,l in enumerate(labels)],'x':0,'y':1.1}],margin={'t':90})
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    cards=''.join(f'<article><small>{label}</small><strong>{value}</strong></article>' for label,value in [('Valid upper-arm reference samples',f'{summary["relative_valid"]}/{len(t)}'),('Relative twist RMSE (common support)',f'{summary["relative_rmse_deg_on_common"]:.3f}°'),('Fixed-world RMSE (common support)',f'{summary["fixed_rmse_deg_on_common"]:.2f}°')])
    out.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EMG2Hand · Orientation & anatomy audit</title><style>body{font:15px system-ui;background:#f5f7f8;color:#203442;max-width:1200px;margin:32px auto;padding:0 20px}h1{font-size:30px}section,article{background:white;border:1px solid #dae3e8;border-radius:12px;padding:16px;margin:16px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}.warning{background:#fff5e7;border-left:4px solid #b67b39;padding:12px}strong{display:block;font-size:24px;margin-top:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>EMG2Hand · Orientation & anatomy audit</h1><p class="warning">SYNTHETIC ONLY. Known twist, idealized mounting, deliberate dropout, off-axis motion and simulated disagreement. Not a human accuracy estimate. Fixed-world mode is deliberately misapplied after the reference starts moving to show why it must not be used without independent evidence. SLERP uses future brackets; offline analysis only.</p><div class="grid">'+cards+'</div><section><h2>Quaternion calibration and quality</h2>'+f.to_html(full_html=False,include_plotlyjs=True)+'</section><section><h2>Curved electrical source geometry</h2><p>Rotate and zoom the 3-D view; select a posture and source. Paths are abstract centerlines, not actual muscles. Electrical source C is intentionally observation-only.</p>'+g.to_html(full_html=False,include_plotlyjs=False)+'</section><section><h2>Audit</h2><pre>'+escape(json.dumps(summary,indent=2))+'</pre></section></html>',encoding='utf8');out.with_suffix('.json').write_text(json.dumps(summary,indent=2,allow_nan=False));return summary
