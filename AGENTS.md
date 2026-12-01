# Development guidelines

- Keep version 0.4.0 until explicitly changed.
- Keep participant data, derived outputs, fitted weights, private hardware designs and third-party assets out of Git. Use sibling Data, Results and External_Resources directories. Respect asset licenses and do not deserialize untrusted checkpoints.
- Never assume electrode count, spacing, arrangement, revision or recording channel order. Use explicit electrode identities, geometry and channel bindings.
- For supported strip sleeves, the documented neutral placement uses the central strip over brachioradialis with a neutral forearm and unbent wrist. Other strips are intended to be evenly spaced when worn; verify fit, side, axial alignment and actual spacing. Separate worn geometry from CAD geometry.
- Validate coordinate frames, units, quaternion conventions, timing, mounting and calibration. Two same-sleeve IMUs are not an independent upper-arm reference.
- Keep electrical muscle-belly sources separate from mechanical actuator paths. Explicitly account for observation-only sources and unobserved actuators.
- Preserve amplitude information, missing-data masks, and trial-disjoint evaluation. Fit transforms inside training folds. Distinguish synthetic results from human-data evidence and modeled effort from measured force.
- Prefer small, tested modules; record experiment provenance and audit changes.
