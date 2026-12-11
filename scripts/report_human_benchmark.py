"""Private standalone HTML report with trial, joint, evaluation scheme and model selection."""
import argparse,json,html
from pathlib import Path
import numpy as np

def nullable(x):
    return np.where(np.isfinite(x),x,None).tolist()

def build(p,meta,out):
    from plotly.offline import get_plotlyjs
    with np.load(p,allow_pickle=False) as d:
        names=d['angle_names'].tolist(); models=d['models'].tolist(); ids=d['trial_id']; schemes=[k.removesuffix('_predictions_deg') for k in d.files if k.endswith('_predictions_deg')]; trials=[]
        for tid in np.unique(ids):
            m=ids==tid; t=d['time'][m]; y=d['target_deg'][m].copy(); y[~d['target_valid'][m]]=np.nan
            trials.append(dict(id=str(tid),gesture=str(d['gesture'][m][0]),orientation=str(d['orientation'][m][0]),time=(t-t[0]).round(5).tolist(),target=nullable(y.round(3)),pred={s:nullable(d[s+'_predictions_deg'][m].round(3)) for s in schemes}))
    report=json.loads(meta.read_text(encoding='utf8')); summary=report['summary']; rows=[]
    for scheme,groups in summary.items():
        for condition,g in groups.items():
            coverage=g.get('common_scored_coverage',g.get('target_coverage',0)); vals=g['macro_trial_rmse_deg']; rows.append('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in [scheme,condition,f'{coverage*100:.1f}%']+[f'{vals[m]:.2f}' if vals.get(m) is not None else '—' for m in models])+'</tr>')
    payload=json.dumps(dict(names=names,models=models,schemes=schemes,trials=trials),allow_nan=False).replace('<','\\u003c')
    page='''<!doctype html><html><head><meta charset="utf-8"><title>EMG2Hand private benchmark</title><style>body{font:15px system-ui;margin:28px auto;max-width:1150px;padding:0 20px;color:#172538;background:#f7f9fc}h1{font-size:26px}section{background:white;padding:20px;margin:18px 0;border:1px solid #dbe3eb;border-radius:12px}label{display:inline-block;margin:8px}select{padding:7px;max-width:300px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}p{line-height:1.5}.sub{color:#526275}</style><script>'''+get_plotlyjs()+'''</script></head><body><h1>EMG2Hand — Human decoding benchmark</h1><p class="sub">Private research output. Targets are unsigned geometric bends, not validated anatomical coordinates. Missing target samples are not imputed. Predictions are out of fold.</p><section><h2>Macro trial RMSE (degrees)</h2><p>Coverage is the fraction of available common scored targets. Lower error is better; missingness may depend on experimental condition.</p><table><thead><tr><th>Split</th><th>Condition</th><th>Coverage</th>'''+''.join('<th>'+html.escape(m)+'</th>' for m in models)+'''</tr></thead><tbody>'''+''.join(rows)+'''</tbody></table></section><section><h2>Trial explorer</h2><label>Scheme <select id="scheme"></select></label><label>Trial <select id="trial"></select></label><label>Joint <select id="joint"></select></label><label>Model <select id="model"></select></label><div id="plot"></div><p id="coverage"></p></section><script>const D='''+payload+''';function fill(id,arr){let e=document.getElementById(id);arr.forEach((x,i)=>{let o=document.createElement('option');o.value=i;o.textContent=x;e.appendChild(o)});e.onchange=draw}fill('scheme',D.schemes);fill('trial',D.trials.map(x=>x.id+' | '+x.orientation+' | '+x.gesture));fill('joint',D.names);fill('model',D.models);document.getElementById('model').value=Math.min(2,D.models.length-1);function draw(){let j=+document.getElementById('joint').value,m=+document.getElementById('model').value,s=D.schemes[+document.getElementById('scheme').value],r=D.trials[+document.getElementById('trial').value];let y=r.target.map(x=>x[j]),p=r.pred[s].map(x=>x[j][m]);Plotly.react('plot',[{x:r.time,y:y,name:'Observed geometric bend',mode:'lines',connectgaps:false,line:{color:'#168b80'}},{x:r.time,y:p,name:D.models[m],mode:'lines',connectgaps:false,line:{color:'#526fb4'}}],{height:400,margin:{t:25,l:55,r:20,b:50},xaxis:{title:'Time in trial (s)'},yaxis:{title:'Bend (deg)'},legend:{orientation:'h'}},{responsive:true,displaylogo:false});document.getElementById('coverage').textContent='Observed target coverage: '+(100*y.filter(x=>x!==null).length/y.length).toFixed(1)+'%';}draw();</script></body></html>'''
    with out.open('x',encoding='utf8') as f:f.write(page)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--predictions',required=True,type=Path);a.add_argument('--output',type=Path);args=a.parse_args();out=args.output or args.predictions.with_suffix('.html');build(args.predictions,args.predictions.with_suffix('.json'),out);print(out)
if __name__=='__main__':main()
