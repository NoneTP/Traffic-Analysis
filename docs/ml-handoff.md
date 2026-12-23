# ML handoff

## Model and class definitions

YOLO26 is the detector family. Puntawit will supply the exact checkpoint,
tracker configuration, and mapping from detector labels to pipeline classes.
Final training data and split assignments, and the held-out footage for
count evaluation, still need confirmation. See the [ML experiment notes](ml-experiments.md)
for the current data audit and candidate splits.

| Vehicle | Pipeline value |
| --- | --- |
| Car | `car` |
| Truck | `truck` |
| Motorcycle | `motorcycle` |
| Pickup Truck | `pickup_truck` |
| Van | `van` |
| Bus | `bus` |

Use `None` for unknown or unsupported labels.

## Setup and inference

Install the package and test dependencies from the checkout with Python 3.11
or newer.

```text
python -m pip install -e ".[test]"
python -m pytest -q tests/test_contracts.py
```

The [source manifest example](../config/sources.example.json) shows the local
video path, counting line, provenance, and timing mode. Relative video paths
resolve from the manifest's directory. Use `decoder` for decoder timestamps
or `cfr` for a source known to have a constant frame rate.

The worker and API read settings from the process environment. The
[environment example](../.env.example) lists the variables.

## Pipeline integration

- The adapter's `predict(frame)` receives a BGR NumPy image, a zero-based frame
  index, and elapsed video time in milliseconds.
- Return a list of detections with a box in the original frame's pixel
  coordinates, a class, an optional confidence score, and a stable track ID
  within the run.
- Implement `reset()` for a new run and `close()` to release resources. A model
  adapter reports `kind="model"` and identifies its checkpoint by SHA-256 hash,
  inference and tracker settings, and class mapping.
- The [synthetic fixture](../tests/fixtures/tracks.json) returns the same six
  track IDs in frames 0 and 1. The boxes move across the example line at
  `y=48` in a 120 × 96 frame. It reports `kind="fixture"`.

## Known limitations

The fixture verifies the interface with known tracks. Detection and tracking
accuracy will be measured with real footage after the YOLO26 adapter is ready.
