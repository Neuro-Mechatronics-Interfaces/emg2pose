import argparse,json
from pathlib import Path
from .io import discover
from .spatial import load_maps,legacy_coords,distances

def main():
    p=argparse.ArgumentParser(prog='emg2hand');s=p.add_subparsers(dest='command',required=True)
    v=s.add_parser('inventory');v.add_argument('--data-root',type=Path,required=True)
    r=s.add_parser('spatial-report');r.add_argument('maps',type=Path);r.add_argument('--output',type=Path,required=True)
    d=s.add_parser('wrist-demo');d.add_argument('--output',type=Path,required=True)
    m=s.add_parser("multisession-report");m.add_argument("--session-map",action="append",nargs=2,metavar=("SESSION","NPZ"),required=True);m.add_argument("--output",type=Path,required=True);m.add_argument("--verified-common-channel-order",action="store_true",help="Required: confirm these archives share equivalent channel identities and ordering")
    c=s.add_parser("prepare");c.add_argument("xdf",type=Path);c.add_argument("labels",type=Path);c.add_argument("--session",required=True);c.add_argument("--subject");c.add_argument("--emg-stream",default="OpenEphys_EMG");c.add_argument("--angle-stream",default="StereoHandTracker_Angles");c.add_argument("--output",type=Path,required=True)
    b=s.add_parser('continuous-demo');b.add_argument('--output',type=Path,required=True);b.add_argument('--split',choices=['trial','orientation','gesture'],default='trial')
    b=s.add_parser('continuous-benchmark');b.add_argument('prepared',type=Path,nargs='+');b.add_argument('--angle-schema',type=Path,required=True);b.add_argument('--output',type=Path,required=True);b.add_argument('--split',choices=['trial','orientation','session','gesture'],default='orientation');b.add_argument('--initial',choices=['rest','measured'],default='rest');b.add_argument('--geometry-manifest',type=Path)
    b=s.add_parser('prepare-batch');b.add_argument('--data-root',type=Path,required=True);b.add_argument('--subject',required=True);b.add_argument('--sessions',nargs='+',required=True);b.add_argument('--run',default='run-001');b.add_argument('--output-dir',type=Path,required=True);b.add_argument('--execute',action='store_true');b.add_argument('--emg-stream',default='OpenEphys_EMG');b.add_argument('--angle-stream',default='StereoHandTracker_Angles')
    g=s.add_parser('extract-layout');g.add_argument('pcb',type=Path);g.add_argument('--contact-footprint',required=True);g.add_argument('--amplifier-footprint',required=True);g.add_argument('--strip-groups',type=Path);g.add_argument('--output',type=Path,required=True)
    g=s.add_parser('geometry-view');g.add_argument('layout',type=Path);g.add_argument('--output',type=Path,required=True)
    g=s.add_parser('posture-demo');g.add_argument('--output',type=Path,required=True);g.add_argument('--contacts',type=int,required=True);g.add_argument('--mismatch-mm',type=float,default=2.);g.add_argument('--seed',type=int,default=43)
    g=s.add_parser('estimate-sources');g.add_argument('prepared',type=Path);g.add_argument('--contacts',type=Path,required=True);g.add_argument('--prior',type=Path,required=True);g.add_argument('--binding',type=Path,required=True);g.add_argument('--posture',type=Path,required=True);g.add_argument('--output',type=Path,required=True);g.add_argument('--regularization',type=float,default=.01)
    g=s.add_parser('posture-stress');g.add_argument('--output',type=Path,required=True);g.add_argument('--seed',type=int,default=43)
    g=s.add_parser('calibrate-posture');g.add_argument('prepared',type=Path);g.add_argument('xdf',type=Path);g.add_argument('--config',type=Path,required=True);g.add_argument('--output',type=Path,required=True)
    g=s.add_parser('orientation-demo');g.add_argument('--output',type=Path,required=True)
    g=s.add_parser('model-inventory');g.add_argument('xml',type=Path)
    g=s.add_parser('export-belly-prior');g.add_argument('xml',type=Path);g.add_argument('--config',type=Path,required=True);g.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='calibrate-posture':
        from .orientation import calibrate_recording
        print(json.dumps(calibrate_recording(a.prepared,a.xdf,a.config,a.output),indent=2))
    elif a.command=='orientation-demo':
        from .orientation_demo import report
        report(a.output)
    elif a.command=='model-inventory':
        from .mujoco_bridge import inventory
        print(json.dumps(inventory(a.xml),indent=2))
    elif a.command=='export-belly-prior':
        from .mujoco_bridge import export_curated_prior
        export_curated_prior(a.xml,a.config,a.output)
    elif a.command=='posture-stress':
        from .posture_demo import stress_test
        stress_test(a.output,a.seed)
    elif a.command=='estimate-sources':
        from .registration import estimate_recording
        print(json.dumps(estimate_recording(a.prepared,a.contacts,a.prior,a.binding,a.posture,a.output,a.regularization),indent=2))
    elif a.command=='posture-demo':
        from .posture_demo import report
        report(a.output,a.seed,a.contacts,a.mismatch_mm)
    elif a.command=='extract-layout':
        from .geometry import extract_kicad
        groups=json.loads(a.strip_groups.read_text()) if a.strip_groups else None
        layout=extract_kicad(a.pcb,a.contact_footprint,a.amplifier_footprint,groups);layout.write(a.output)
    elif a.command=='geometry-view':
        from .geometry import Layout
        from .geometry_viewer import view_layout
        view_layout(Layout.read(a.layout),a.output)
    elif a.command=='inventory':
        print(json.dumps([str(x.relative_to(a.data_root.resolve())) for x in discover(a.data_root)],indent=2))
    elif a.command=='multisession-report':
        from .benchmark import build_multisession_report
        if not a.verified_common_channel_order: p.error("legacy multisession comparison requires verified common channel identities/order; channel count alone is insufficient")
        build_multisession_report(dict(a.session_map),a.output,verified_common_channel_order=True)
    elif a.command=='prepare-batch':
        from .batch import prepare_batch
        result=prepare_batch(a.data_root,a.subject,a.sessions,a.output_dir,a.run,a.execute,a.emg_stream,a.angle_stream)
        print(json.dumps(result,indent=2))
    elif a.command=='prepare':
        from .dataset import prepare_xdf
        prepare_xdf(a.xdf,a.labels,a.session,a.output,emg_stream=a.emg_stream,angle_stream=a.angle_stream,subject=a.subject)
    elif a.command in ('continuous-demo','continuous-benchmark'):
        from .continuous import synthetic,load_prepared,evaluate
        from .playback import report
        demo=a.command=='continuous-demo'
        data=synthetic() if demo else load_prepared(a.prepared,json.loads(a.angle_schema.read_text()),a.geometry_manifest)
        initial='rest' if demo else a.initial
        result=evaluate(data,kind=a.split,initial=initial)
        report(data,result,a.output,'SYNTHETIC FIXTURE — not human recordings' if demo else 'PRIVATE RECORDING — user-supplied angle mapping, uncalibrated dynamics',a.split,initial,layout=data.get("layout"))
    elif a.command=='wrist-demo':
        from .wrist_demo import build_wrist_demo
        build_wrist_demo(a.output)
    else:
        from .report import build_report
        build_report(load_maps(a.maps),a.output)


if __name__ == "__main__":
    main()
