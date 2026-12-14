"""Display-only muscle envelopes for the MyoSim attachment routes."""

import numpy as np


def muscle_profile(name, region, neutral_length_m):
    """Return belly extent, peak, transverse radius and thickness ratio.

    Fractions follow the rig's origin-to-insertion path. Radii set the visual
    silhouette in millimetres. Neither quantity estimates participant anatomy.
    """
    code = name.split("_tendon", 1)[0].upper()
    if region != "Arm":
        return [.10, .87, .50, float(np.clip(neutral_length_m * 32, 1.3, 5.5)), .64]
    if code.startswith("DELT"):
        return [.06, .88, .34, 16., .59]
    if code.startswith(("PECM", "LAT")):
        return [.04, .78, .28, 15., .34]
    if code.startswith(("SUPSP", "INFSP", "SUBSC", "TMIN", "TMAJ")):
        return [.07, .84, .35, 10., .56]
    if code == "BICLONG":
        return [.33, .83, .51, 13., .82]
    if code == "BICSHORT":
        return [.18, .78, .51, 12., .81]
    if code.startswith("TRI"):
        return [.10, .78, .42, 12., .73]
    if code in ("BRA", "CORB", "ANC", "SUP", "PT", "PQ"):
        return [.08, .89, .43, 9. if code in ("BRA", "PT") else 5., .63]
    if code.startswith(("FDS", "FDP", "EDC", "EDM", "EIP", "FPL", "EPL", "EPB", "APL")):
        return [.06, .48, .32, 5.1, .78]
    if code.startswith(("ECR", "ECU", "FCR", "FCU", "PL", "BRD")):
        return [.06, .61, .34, 8.5 if code == "BRD" else 6.1, .72]
    return [.09, .80, .39, 3.2, .68]
