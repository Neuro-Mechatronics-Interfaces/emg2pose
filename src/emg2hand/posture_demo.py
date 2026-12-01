"""Synthetic stress test for geometry-informed source estimation.
No anatomical muscle labels or participant data. Source positions known by construction.
"""
import json
from pathlib import Path
import numpy as np
from .registration import RegisteredContacts,SourcePrior,estimate
from .continuous import Dynamics,splits,segments,metrics
from .decoders import baseline


def fixture(seed=43,n_contacts=41,mismatch_mm=2.):
    if n_contacts<1 or mismatch_mm<0:raise ValueError('invalid demo parameters')
    rng=np.random.default_rng(seed);r=35.;theta=rng.uniform(-np.pi,np.pi,n_contacts);z=rng.uniform(-65,65,n_contacts)
    contacts=RegisteredContacts(tuple(f'SYN-{i:03}' for i in range(n_contacts)),np.c_[r*np.cos(theta),r*np.sin(theta),z],'synthetic_forearm','synthetic irregular contact set')
    names=tuple(f'abstract {side} {joint}' for side in ('positive','negative') for joint in ('wrist','MCP','PIP'))
    # All positions and shift coefficients are illustrative, NOT forearm anatomy.
    p=np.array([-90.,0.,90.]);ang=np.linspace(-np.pi,np.pi,6,endpoint=False)+.12;source_z=np.array([-25,20,0,25,-20,0]);delta=np.array([.85,.7,-.6,-.7,.55,-.8]);width=np.full(6,19.)
    def paths(postures):
        s=[]
        for phi in postures:
            th=ang+delta*phi/90
            xy=np.c_[25*np.cos(th),25*np.sin(th)]
            s.append(np.stack([np.c_[xy,source_z-35],np.c_[xy,source_z+35]],axis=1))
        return np.array(s)
    nominal=SourcePrior(names,p,paths(p),width,contacts.frame,'synthetic independent nominal geometry')
    # True source geometry is perturbed from the nominal prior, avoiding exact inversion.
    p_truth=np.array([-90.,-45.,0.,45.,90.]);true_segments=paths(p_truth)
    true_segments+=rng.normal(0,mismatch_mm,(1,6,1,3));true_segments[:,:,0,2]+=np.sin(p_truth[:,None]*np.pi/180)*3
    truth=SourcePrior(names,p_truth,true_segments,width*1.08,contacts.frame,'synthetic perturbed truth')
    model=Dynamics();t=np.arange(0,2.5,.02);chunks=[]
    for phi in (-90.,-45.,0.,45.,90.):
        for j in range(3):
            for rep in range(2):
                u=np.zeros((len(t),3));u[:,j]=(.12+.08*rng.random())*np.sin(2*np.pi*(.55+.2*rng.random())*t)*np.minimum(t/.3,1);u[:,(j+1)%3]=.03*np.sin(2*np.pi*.7*t)
                s=np.c_[np.maximum(u,0),np.maximum(-u,0)];q,_,_=model.simulate(t,u);e=np.maximum(s@truth.matrix(contacts,phi).T+.012*rng.normal(size=(len(t),n_contacts))+.02,0);n=len(t)
                chunks.append({'time':t,'emg_rms':e,'angles':q,'trial_id':np.full(n,f'{phi}/{j}/{rep}'),'orientation':np.full(n,str(phi)),'gesture':np.full(n,str(j)),'session':np.full(n,'synthetic'),'posture_deg':np.full(n,phi),'source_truth':s})
    d={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    return d,contacts,nominal


def evaluate_fixture(seed=43,n_contacts=41,mismatch_mm=2.):
    d,contacts,prior=fixture(seed,n_contacts,mismatch_mm);e=d['emg_rms'];p=d['posture_deg'];q=d['angles'];truth=d['source_truth'];model=Dynamics();n=len(e)
    # Prior and noise floor specified by synthetic generator, never fit to held-out EMG.
    fixed=estimate(e,contacts,prior,np.zeros(n),noise_floor=np.full(e.shape[1],.02));conditioned=estimate(e,contacts,prior,p,noise_floor=np.full(e.shape[1],.02))
    estimates={'fixed prior':fixed,'conditioned prior':conditioned};pred={k:np.empty_like(q) for k in ['raw ridge','fixed prior + ridge','conditioned prior + ridge','fixed prior + physics','conditioned prior + physics']};audit=[]
    for held,train,test in splits(d,'orientation'):
        pred['raw ridge'][test]=baseline().fit(e[train],q[train]).predict(e[test])
        for name,(u,_,_,_) in estimates.items():
            pred[name+' + ridge'][test]=baseline().fit(u[train],q[train]).predict(u[test])
            # Fit training-only linear mapping from estimated sources to inverse-dynamics pseudo-drives.
            xx=[];yy=[]
            for seg in segments(d,train):
                target,keep=model.pseudo_drive(d['time'][seg],q[seg]);xx.append(u[seg[keep]]);yy.append(target[keep])
            fit=baseline(alpha=1.).fit(np.concatenate(xx),np.concatenate(yy));drive=np.clip(fit.predict(u[test]),-1,1);mapping={i:j for j,i in enumerate(test)}
            for seg in segments(d,test):
                pred[name+' + physics'][seg]=model.simulate(d['time'][seg],drive[[mapping[i] for i in seg]])[0]
        audit.append({'held_out_deg':float(held),'train_trials':len(set(d['trial_id'][train])),'test_trials':len(set(d['trial_id'][test]))})
    summary={}
    for name,(u,recon,resid,diag) in estimates.items():
        summary[name]={'source_rmse':float(np.sqrt(np.mean((u-truth)**2))),'feature_rmse':float(np.sqrt(np.mean(resid**2))),'diagnostics':diag}
    return d,contacts,prior,estimates,pred,summary,metrics(d,pred),audit


def report(output,seed=43,n_contacts=41,mismatch_mm=2.):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    d,c,p,ests,pred,summary,m,audit=evaluate_fixture(seed,n_contacts,mismatch_mm)
    names=p.names;theta=np.degrees(np.arctan2(c.xyz_mm[:,1],c.xyz_mm[:,0]));z=c.xyz_mm[:,2];angles=p.posture_deg
    # One panel for each independently configured geometry knot and each source.
    f=go.Figure();labels=[]
    for phi in angles:
        h=p.matrix(c,phi)
        for j,name in enumerate(names):
            labels.append(f'{phi:+.0f}° · {name}')
            f.add_trace(go.Scatter(mode='markers',x=theta,y=z,text=c.ids,marker={'size':12,'color':h[:,j],'colorscale':'Viridis','cmin':0,'cmax':1,'showscale':True},visible=len(labels)==1,hovertemplate='%{text}<br>angle %{x:.1f}°<br>axial %{y:.1f} mm<br>sensitivity %{marker.color:.3f}<extra></extra>'))
    f.update_layout(template='plotly_white',height=450,title='Synthetic source sensitivity in worn coordinates',xaxis_title='Contact azimuth (deg)',yaxis_title='Axial position (mm)',updatemenus=[{'buttons':[{'label':l,'method':'update','args':[{'visible':[i==j for i in range(len(labels))]}]} for j,l in enumerate(labels)],'x':0,'y':1.13}])
    b=go.Figure()
    for name in pred:b.add_bar(name=name,x=[r['joint'] for r in m if r['model']==name],y=[r['rmse_deg'] for r in m if r['model']==name])
    b.update_layout(template='plotly_white',barmode='group',height=420,yaxis_title='Trial-weighted RMSE (deg)',title='Leave-one-orientation-out decoding')
    # Plot all source traces for selectable trial; independent joint reference/predictions in same timebase.
    k=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=['Abstract source amplitude (arbitrary units)','Joint trajectory (degrees)'])
    trial_ids=np.unique(d['trial_id']);controls=[];ntr=5
    for ti,tid in enumerate(trial_ids):
        idx=np.flatnonzero(d['trial_id']==tid);t=d['time'][idx];j=int(d['gesture'][idx[0]]);source=j
        traces=[('Source truth',d['source_truth'][idx,source],1),('Fixed prior estimate',ests['fixed prior'][0][idx,source],1),('Conditioned prior estimate',ests['conditioned prior'][0][idx,source],1),('Reference angle',np.degrees(d['angles'][idx,j]),2),('Conditioned physics',np.degrees(pred['conditioned prior + physics'][idx,j]),2)]
        for label,y,row in traces:k.add_trace(go.Scatter(x=t,y=y,name=label,visible=ti==0,mode='lines'),row=row,col=1)
        controls.append({'label':tid,'method':'update','args':[{'visible':[v//ntr==ti for v in range(len(trial_ids)*ntr)]}]})
    k.update_layout(template='plotly_white',height=650,updatemenus=[{'buttons':controls,'x':0,'y':1.13}],legend={'orientation':'h'},margin={'t':100});k.update_xaxes(title_text='Time (s)',row=2,col=1)
    payload={'seed':seed,'n_contacts':n_contacts,'mismatch_mm':mismatch_mm,'provenance':'synthetic, independently specified nominal geometry; not human data','source_summary':summary,'joint_metrics':m,'folds':audit}
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    cards=''.join(f'<article><h3>{name}</h3><p>Source RMSE <strong>{v["source_rmse"]:.4f}</strong></p><p>Feature RMSE <strong>{v["feature_rmse"]:.4f}</strong></p></article>' for name,v in summary.items())
    out.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EMG2Hand | Geometry-conditioned source laboratory</title><style>body{font:15px system-ui;color:#203342;background:#f5f7f8;max-width:1150px;margin:32px auto;padding:0 20px}section,article{background:white;border:1px solid #dae3e8;border-radius:12px;padding:16px;margin:16px 0}h1{font-size:30px}p{line-height:1.5}.warning{border-left:4px solid #c08141;background:#fff7e8;padding:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}strong{font-size:20px}pre{white-space:pre-wrap}</style><h1>EMG2Hand · Geometry-conditioned source laboratory</h1><p class="warning">SYNTHETIC ONLY — arbitrary contact geometry and abstract sources. The simulator uses the same reduced-order equations for reference and prediction. Independent nominal geometry is available at test postures; this is not zero-calibration human decoding, anatomical muscle force or NeuroMotion validation.</p><p>Five held-out forearm orientations; 30 trials; '+str(n_contacts)+' irregularly placed contacts. The true generating geometry differs from the nominal prior.</p><div class="grid">'+cards+'</div><section>'+f.to_html(full_html=False,include_plotlyjs=True)+'</section><section>'+b.to_html(full_html=False,include_plotlyjs=False)+'</section><section>'+k.to_html(full_html=False,include_plotlyjs=False)+'</section><section><h2>Audit and numerical diagnostics</h2><pre>'+json.dumps(payload,indent=2)+'</pre></section></html>',encoding='utf-8');out.with_suffix('.json').write_text(json.dumps(payload,indent=2,allow_nan=False));return payload


def stress_test(output,seed=43,contact_counts=(17,41,65),mismatches=(0,2,5,10)):
    """Deterministic sensitivity study. Counts use distinct synthetic layouts,
    not nested subsets; cannot infer a causal advantage of electrode count."""
    import plotly.graph_objects as go
    rows=[]
    for n in contact_counts:
        for mismatch in mismatches:
            d,c,p=fixture(seed,n,mismatch);e=d['emg_rms'];truth=d['source_truth'];floor=np.full(n,.02)
            row={'contacts':n,'mismatch_mm':mismatch}
            for name,phi in [('fixed',np.zeros(len(e))),('conditioned',d['posture_deg'])]:
                u,_,_,_=estimate(e,c,p,phi,noise_floor=floor);row[name]=float(np.sqrt(np.mean((u-truth)**2)))
            rows.append(row)
    fig=go.Figure()
    for n in contact_counts:
        r=[x for x in rows if x['contacts']==n]
        for name in ('fixed','conditioned'):
            fig.add_trace(go.Scatter(x=[x['mismatch_mm'] for x in r],y=[x[name] for x in r],mode='lines+markers',name=f'{n} contacts · {name}',visible=n==contact_counts[0]))
    fig.update_layout(template='plotly_white',height=500,title='Source-estimation sensitivity to nominal geometry mismatch',xaxis_title='Perturbation scale (mm)',yaxis_title='Source RMSE (arbitrary units)',updatemenus=[{'buttons':[{'label':str(n)+' contacts','method':'update','args':[{'visible':[i//2==j for i in range(2*len(contact_counts))]}]} for j,n in enumerate(contact_counts)]}])
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>EMG2Hand | Geometry robustness</title><body style="font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 18px;color:#213344"><h1>Geometry robustness · synthetic stress test</h1><p>Source positions, movement and sensor geometry are generated synthetically. Mismatch is the standard deviation of the random source position perturbation, not a measured registration error. Even at 0 mm, the true source widths and a posture-dependent endpoint differ from nominal. Contact counts use distinct random layouts and independently generated trials; do not interpret between-count differences as causal effects of channel reduction. Fixed seed, no confidence intervals.</p>'+fig.to_html(full_html=False,include_plotlyjs=True)+'</body></html>',encoding='utf-8')
    out.with_suffix('.json').write_text(json.dumps({'seed':seed,'provenance':'synthetic','rows':rows},indent=2),encoding='utf-8');return rows
