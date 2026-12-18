"""Descriptive benchmark of *averaged*, normalized legacy maps, never kinematics."""
from itertools import combinations
import numpy as np
from sklearn.decomposition import NMF
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import normalize
from .spatial import load_maps, distances, legacy_coords


def read_sessions(paths):
    rows=[]; maps=[]
    for session,path in sorted(paths.items()):
        for key,value in sorted(load_maps(path).items()):
            gesture,orientation=key.rsplit('__',1)
            rows.append((session,gesture,orientation));maps.append(value)
    if not rows: raise ValueError('no maps')
    return np.asarray(rows),np.asarray(maps)


def folds(rows, mode):
    sessions,gestures,orientations=rows.T
    if mode=='session':
        for s in np.unique(sessions): yield s,sessions!=s,sessions==s
    elif mode=='orientation':
        for o in np.unique(orientations): yield o,orientations!=o,orientations==o
    elif mode=='session_orientation':
        for s in np.unique(sessions):
            for o in np.unique(orientations):
                yield f'{s}/{o}',(sessions!=s)&(orientations!=o),(sessions==s)&(orientations==o)
    else: raise ValueError('unknown split')


def nearest_centroid(x,y,test):
    classes=np.unique(y)
    centers=np.stack([x[y==c].mean(axis=0) for c in classes])
    return classes[np.argmin(((test[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1)]


def evaluate(rows,x,k=6):
    labels=rows[:,1]; results=[]
    for mode in ('session','orientation','session_orientation'):
        for held,train,test in folds(rows,mode):
            if not train.any() or not test.any(): continue
            # Normalize sample norms independently; learned factorization only on training data.
            a,b=normalize(x[train]),normalize(x[test]); y=labels[train]; truth=labels[test]
            if set(truth)-set(y): raise ValueError('unseen gesture class in fold')
            raw=nearest_centroid(a,y,b)
            nmf=NMF(n_components=min(k,a.shape[0],a.shape[1]),init='nndsvda',random_state=42,max_iter=5000,tol=1e-4)
            z=nmf.fit_transform(a); ztest=nmf.transform(b)
            pred=nearest_centroid(normalize(z),y,normalize(ztest))
            for method,p in [('raw centroid',raw),('NMF centroid',pred)]:
                results.append(dict(mode=mode,held=held,method=method,n_train=int(train.sum()),n_test=int(test.sum()),accuracy=float(accuracy_score(truth,p)),truth=truth.tolist(),pred=p.tolist(),nmf_iterations=int(nmf.n_iter_),nmf_converged=bool(nmf.n_iter_<nmf.max_iter)))
    return results


def spatial_summary(rows,x):
    out=[]
    for s in np.unique(rows[:,0]):
        for g in np.unique(rows[:,1]):
            idx=np.flatnonzero((rows[:,0]==s)&(rows[:,1]==g))
            for a,b in combinations(idx,2):
                out.append(dict(session=s,gesture=g,pair=' / '.join(sorted([rows[a,2],rows[b,2]])),**distances(x[a],x[b],legacy_coords(x.shape[1]))))
    return out


def build_multisession_report(paths,output,*,verified_common_channel_order=False):
    if not verified_common_channel_order:raise ValueError("verify common contact identities and channel order before pooling legacy maps")
    from pathlib import Path
    import json
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    rows,x=read_sessions(paths); records=evaluate(rows,x); spatial=spatial_summary(rows,x)
    fig=make_subplots(rows=2,cols=1,subplot_titles=['Mean correlation distance by session','Held-out gesture identification (averaged maps)'],vertical_spacing=.14)
    pairs=sorted({r['pair'] for r in spatial}); sessions=sorted(paths)
    for pair in pairs:
        fig.add_trace(go.Bar(name=pair,x=sessions,y=[np.mean([r['correlation'] for r in spatial if r['session']==s and r['pair']==pair]) for s in sessions]),row=1,col=1)
    for method in ('raw centroid','NMF centroid'):
        rr=[r for r in records if r['method']==method]
        fig.add_trace(go.Bar(name=method,x=[r['mode']+': '+r['held'] for r in rr],y=[r['accuracy']*100 for r in rr],customdata=[[r['n_train'],r['n_test']] for r in rr],hovertemplate='%{x}<br>Accuracy %{y:.1f}%<br>Train %{customdata[0]}, test %{customdata[1]}<extra></extra>'),row=2,col=1)
    fig.update_yaxes(title='1 − Pearson r',row=1,col=1);fig.update_yaxes(title='Accuracy (%)',range=[0,105],row=2,col=1)
    fig.update_xaxes(tickangle=-35,row=2,col=1);fig.update_layout(barmode='group',height=850,template='plotly_white',margin=dict(t=70,b=180))
    labels=sorted(set(rows[:,1])); conf=go.Figure()
    for method in ('raw centroid','NMF centroid'):
        rr=[r for r in records if r['method']==method and r['mode']=='session'];cm=confusion_matrix(sum([r['truth'] for r in rr],[]),sum([r['pred'] for r in rr],[]),labels=labels)
        conf.add_trace(go.Heatmap(z=cm,x=labels,y=labels,colorscale='Blues',visible=method=='raw centroid',name=method,hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'))
    conf.update_layout(template='plotly_white',height=760,title='Leave-one-session-out confusion matrix',xaxis_title='Predicted',yaxis_title='Actual',updatemenus=[dict(buttons=[dict(label=m,method='update',args=[{'visible':[i==j for i in range(2)]}]) for j,m in enumerate(['raw centroid','NMF centroid'])])],margin=dict(l=160,b=150))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    html='<!doctype html><html><head><meta charset="utf-8"><title>EMG2Hand multi-session benchmark</title><style>body{font:16px system-ui;color:#213344;max-width:1250px;margin:32px auto;padding:0 24px}h1{font-size:32px} .note{background:#eef3f7;padding:16px;border-radius:8px}</style></head><body><h1>EMG2Hand | Multi-session spatial benchmark</h1><p class="note">PRIVATE participant-derived results. Averaged normalized gesture-orientation maps, not independent raw trials or continuous kinematic predictions. NMF fitted separately within every fold.</p>'+fig.to_html(full_html=False,include_plotlyjs=True)+conf.to_html(full_html=False,include_plotlyjs=False)+'</body></html>'
    output.write_text(html,encoding='utf-8'); output.with_suffix('.json').write_text(json.dumps({'folds':records,'spatial':spatial},indent=2),encoding='utf-8')
    return records,spatial
