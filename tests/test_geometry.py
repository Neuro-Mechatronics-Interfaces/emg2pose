import numpy as np
import pytest
from emg2hand.geometry import Contact, Layout, worn_projection, extract_kicad
from emg2hand.spatial import load_maps
from emg2hand.continuous import synthetic

def test_arbitrary_layout_binding(tmp_path):
    l=Layout((Contact('e4','left',0,0),Contact('e9','middle',17,2),Contact('e1','right',35,9)))
    p=tmp_path/'layout.csv';l.write(p);assert Layout.read(p)==l
    b=l.bind(['A','C'],{'A':'e1','C':'e4'});assert b.ids==('e1','e4')
    with pytest.raises(ValueError):l.bind(['A'],{'A':'missing'})
    with pytest.raises(ValueError):l.bind(['A','B'],{'A':'e1','B':'e1'})
    with pytest.raises(ValueError):l.bind(['A','B'],{'A':'e1'})

def test_worn_spacing_and_anchor():
    l=Layout(tuple(Contact(str(i),str(i),x,0) for i,x in enumerate([0,80,190])))
    p=worn_projection(l,anchor_strip='1',strip_pitch_mm=20,circumference_mm=200,distal_sign=1,circumferential_sign=1,strip_order=['0','1','2'])
    np.testing.assert_allclose(np.arctan2(p[:,1],p[:,0]),[-np.pi/5,0,np.pi/5]);assert np.allclose(p[:,2],0)
    with pytest.raises(ValueError):worn_projection(l,anchor_strip='1',strip_pitch_mm=110,circumference_mm=200,distal_sign=1,circumferential_sign=1,strip_order=['0','1','2'])

def test_arbitrary_channel_count(tmp_path):
    p=tmp_path/'maps.npz';np.savez(p,g__neutral=np.arange(7)+1);assert load_maps(p)['g__neutral'].shape==(7,)
    assert synthetic(n_channels=17)['emg_rms'].shape[1]==17

def test_extract(tmp_path):
    p=tmp_path/'board';p.write_text('(kicad_pcb\n\t(footprint "contact"\n(at 4 7)\n(property "Reference" "E1")\n(pad "1" smd circle (at 0 0) (net "a")))\n\t(footprint "amp"\n(at 0 0)\n(property "Reference" "U2")\n(pad "1" smd circle (at 0 0) (net "a") (pinfunction "IN7"))))')
    l=extract_kicad(p,'contact','amp',[[4]]);assert l.contacts[0]==Contact('E1','0',4,7,'U2','IN7','a')
