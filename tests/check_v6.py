"""CPU checks for the v6 pieces (no data, no downloads): python tests/check_v6.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import personas as ps, v6data as v6

comp = json.dumps({"unit": "Flat 302", "area": "Aparna Sarovar Zenith", "landmark": "opposite Ratnadeep Supermarket",
                   "locality": "Nallagandla", "city": "Hyderabad", "pincode": "500019"})
orig = "Flat 302, Aparna Sarovar Zenith, opposite Ratnadeep Supermarket, Nallagandla, Hyderabad, 500019"
REL, REF = "ACROSS_THE_ROAD", "Ratnadeep Supermarket"
keep = lambda rw, p: ps.keep_persona(orig, rw, comp, REL, REF, p)

assert keep("flat 302 aparna sarovar zenith opp ratnadeep supermarket nallagandla", 0)[0]          # techie may drop city, pincode
assert keep("Flat 302, Aparna Sarovar Zenith, Opp. Ratnadeep Supermarket, Nallagandla, Hyderabad", 1) == (False, "number lost")
assert keep("Ratnadeep Supermarket eduruga, Flat 302, Aparna Sarovar Zenith, Nallagandla, Hyd 500019", 3)[0]   # Telugu 'opposite'
assert keep("opp ratnadeep supermarket, aparna sarovar zenith, nallagandla", 6)[0]                 # rider drops flat and pincode
assert keep("Flat 303, Aparna Sarovar Zenith, opposite Ratnadeep Supermarket, Nallagandla, Hyderabad 500019", 8)[0] is False
assert keep("Flat 302, Aparna Sarovar Zenith, opposite Ratnadeep Supermarket, Nallagandla, Hyderabad 500019, call 98765 43210", 7)[0] is False
assert keep("flat 302, aparna sarovar zenith, ratnadeep supermarket ke paas, nallagandla 500019", 2)[0] is False  # opposite -> near
assert keep("Flat 302, opposite Ratnadeep Supermarket, Nallagandla, Hyderabad 500019", 7) == (False, "area lost")
assert len(ps.PERSONAS) == 10 and all(p["id"] == i for i, p in enumerate(ps.PERSONAS))
for p in ps.PERSONAS:                                  # every persona's own examples must be plain one-liners
    assert all("\n" not in e for e in p["examples"])
rng = np.random.default_rng(0)
assert any(ch.isdigit() for ch in ps.post_noise("Flat 302, Kondapur", 2, rng))

assert v6._replace_once("near Ratnadeep, Kondapur", "Ratnadeep", "Vijetha") == "near Vijetha, Kondapur"
assert v6._replace_once("near ratnadeep, kondapur", "Ratnadeep", "Vijetha") == "near vijetha, kondapur"
assert v6._replace_once("near Ratnadeepam", "Ratnadeep", "X") is None
assert v6._after_last("Kondapur, Hyderabad, 500084", "Hyderabad", "R.R. Dist", False) == "Kondapur, Hyderabad, R.R. Dist, 500084"
assert v6._prefix("kondapur hyd", "Shop No 4", True) == "shop no 4 kondapur hyd"
print("check_v6: all good")
