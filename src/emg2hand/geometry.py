"""Hardware-independent contact geometry and explicit recording bindings.

Coordinates are local design millimeters, never inferred from recording count.
A worn projection is a configurable approximation, not measured anatomy.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import re
import numpy as np

@dataclass(frozen=True)
class Contact:
    electrode_id: str
    strip_id: str
    x_mm: float
    y_mm: float
    amplifier: str = ''
    input_pin: str = ''
    net: str = ''

@dataclass(frozen=True)
class Layout:
    contacts: tuple[Contact, ...]
    def __post_init__(self):
        if not self.contacts: raise ValueError('empty layout')
        ids=[c.electrode_id for c in self.contacts]
        if any(not x for x in ids) or len(set(ids))!=len(ids): raise ValueError('electrode IDs must be unique and nonempty')
        if not np.isfinite(self.xy).all(): raise ValueError('nonfinite coordinates')
    @property
    def xy(self): return np.array([(c.x_mm,c.y_mm) for c in self.contacts],float)
    @property
    def ids(self): return tuple(c.electrode_id for c in self.contacts)
    @classmethod
    def read(cls,path):
        with Path(path).open(newline='',encoding='utf-8-sig') as f:
            return cls(tuple(Contact(r['electrode_id'],r.get('strip_id',''),float(r['x_mm']),float(r['y_mm']),r.get('amplifier',''),r.get('input_pin',''),r.get('net','')) for r in csv.DictReader(f)))
    def write(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(Contact.__dataclass_fields__));w.writeheader();w.writerows(vars(c) for c in self.contacts)
    def bind(self,channel_ids,mapping):
        """Map acquisition labels to contacts. No inference from count or pin names.
        Partial coverage is allowed; every selected input must have an explicit unique binding.
        """
        ids=tuple(channel_ids)
        if len(set(ids))!=len(ids) or not ids: raise ValueError('unique recording labels required')
        if set(mapping)!=set(ids): raise ValueError('binding must match selected recording labels exactly')
        target=[mapping[x] for x in ids]
        if len(set(target))!=len(target) or set(target)-set(self.ids): raise ValueError('unknown or duplicate electrode binding')
        by_id={c.electrode_id:c for c in self.contacts}
        return Layout(tuple(by_id[x] for x in target))


def read_binding(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    result={r['channel_id']:r['electrode_id'] for r in rows}
    if len(result)!=len(rows): raise ValueError('duplicate channel labels')
    return result


def worn_projection(layout, *, anchor_strip, strip_pitch_mm, circumference_mm, distal_sign, circumferential_sign, axial_offset_mm=0., anchor_angle_deg=0., strip_order=None):
    """Project longitudinal strips onto a circular forearm approximation.

    Design gaps are discarded; the user supplies measured worn strip-center arc pitch.
    Local within-strip offsets are retained. Angle zero is the specified anatomical anchor.
    Coordinates are [radial x, radial y, axial z] in mm, not a global anatomical frame.
    An explicit ordered strip list is required; non-strip arrays should instead supply measured 3-D positions.
    """
    if not np.isfinite([strip_pitch_mm,circumference_mm,axial_offset_mm,anchor_angle_deg]).all() or strip_pitch_mm<=0 or circumference_mm<=0: raise ValueError('positive measured circumference and strip pitch required')
    if distal_sign not in (-1,1) or circumferential_sign not in (-1,1): raise ValueError('explicit signs required')
    strips={c.strip_id for c in layout.contacts}
    if not strip_order or len(set(strip_order))!=len(strip_order) or set(strip_order)!=strips or '' in strips or anchor_strip not in strips: raise ValueError('explicit complete strip order and anchor required')
    xy=layout.xy;labels=np.array([c.strip_id for c in layout.contacts]);r=circumference_mm/(2*np.pi);arc=np.empty(len(xy)); anchor=strip_order.index(anchor_strip)
    for i,s in enumerate(strip_order):
        m=labels==s; arc[m]=(i-anchor)*strip_pitch_mm+xy[m,0]-xy[m,0].mean()
    if np.ptp(arc)>=circumference_mm: raise ValueError('array wraps onto itself; inspect worn geometry')
    theta=np.deg2rad(anchor_angle_deg)+circumferential_sign*arc/r
    z=distal_sign*(xy[:,1]-xy[labels==anchor_strip,1].mean())+axial_offset_mm
    return np.column_stack((r*np.cos(theta),r*np.sin(theta),z))


def extract_kicad(path,footprint,amplifier_footprint,strip_groups=None):
    """Extract selected single-pad electrode footprints and trace nets to IN pins.
    Supports KiCad text boards with property Reference fields and single contact pad
    at local (0,0). Explicit footprint selectors prevent treating unrelated pads as EMG.
    Strip grouping, if requested, is an explicit list of design X-coordinate groups.
    """
    blocks=re.split(r'\n\t\(footprint ',Path(path).read_text(encoding='utf8'))[1:]; nets={}; raw=[]
    for b in blocks:
        name=b.split('"')[1];ref=re.search(r'\(property "Reference" "([^"]+)"',b)
        if not ref: continue
        ref=ref[1];pads=b.split('(pad ')[1:]
        if name==amplifier_footprint:
            for p in pads:
                net=re.search(r'\(net (?:\d+ )?"([^"]+)"\)',p);pin=re.search(r'\(pinfunction "(IN\d+)"\)',p)
                if net and pin:
                    if net[1] in nets: raise ValueError('ambiguous input net')
                    nets[net[1]]=(ref,pin[1])
        if name==footprint:
            if len(pads)!=1: raise ValueError(f'{ref}: expected single pad')
            a=re.search(r'\(at ([\d.-]+) ([\d.-]+)',b);local=re.search(r'\(at ([\d.-]+) ([\d.-]+)',pads[0]);net=re.search(r'\(net (?:\d+ )?"([^"]+)"\)',pads[0])
            if not a or not local or any(float(v)!=0 for v in local.groups()) or not net: raise ValueError(f'{ref}: unsupported contact geometry')
            raw.append((ref,float(a[1]),float(a[2]),net[1]))
    if not raw: raise ValueError('no selected contacts')
    contacts=[]
    for ref,x,y,net in raw:
        hits=[str(i) for i,g in enumerate(strip_groups or []) if any(abs(x-v)<1e-5 for v in g)]
        if strip_groups is not None and len(hits)!=1: raise ValueError(f'{ref}: ambiguous strip grouping')
        amp,pin=nets.get(net,('',''));contacts.append(Contact(ref,hits[0] if hits else '',x,y,amp,pin,net))
    return Layout(tuple(sorted(contacts,key=lambda c:(c.x_mm,c.y_mm,c.electrode_id))))
