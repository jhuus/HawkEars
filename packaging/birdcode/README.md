# BirdCODE release preparation

Use Python 3.12 or later and the updated HawkEars and BriteKit checkouts.
Prepare a full model bundle containing both Canada/Northern USA and Global:

```sh
python scripts/prepare_birdcode.py --output /path/to/birdcode-full
python scripts/package_birdcode.py --checkpoint /path/to/birdcode-full --output /path/to/birdcode-both-scopes.zip
```

Preparation downloads the immutable upstream revision recorded in
`region-data/canada/birdcode-mapping.json`, checks the source labels and tensor
shapes, and includes a pinned local ConvNeXt configuration. Existing Hugging
Face cache entries can be used offline with `HF_HUB_OFFLINE=1`.

The bundle stores one complete checkpoint and a versioned `scopes.json`.
Global uses the original labels, classifier and prototypes. Canada/Northern USA
selects classifier rows and their independent prototype groups in upstream
order, in memory before constructing the detector. The full checkpoint on disk
is never pruned or rewritten. Switching scope requires no additional download.
Global analysis, taxonomy, filtering and GUI support are separate later work;
installation of Global assets does not enable Global analysis in HawkEars yet.

`provenance.json` records the source revision, backbone provenance, label count
and SHA-256 hashes of all model inputs and scope metadata. The packager validates
these and includes the notices from `install/canada/data/licenses/`. It writes
a reproducible ZIP and `.zip.sha256` sidecar. Keep both together. Legacy regional
archives and `Linux-models.zip` are not dual-scope installation archives.
`scripts/prune_birdcode.py` remains available for regional exports.

## Patched runtime wheel

Use the transferred `sound_event_detection-0.1.0+hawkears.1-py3-none-any.whl`.
Its pinned SHA-256 is
`32ca35d4e8a50f930d8c276324ca681f68ed5d921a38ca9ad6e13420aa8f273f`.
It supports local ConvNeXt configuration, so inference needs no model downloads.

To rebuild it, start from Earth Species Project's `sound-event-detection`
commit `617c6408fdd1b56c3873ef2d17006ffbaee61783`. Apply
[the offline patch](sound-event-detection-offline.patch) using
`git apply --ignore-space-change /path/to/HawkEars/packaging/birdcode/sound-event-detection-offline.patch`.
Set the version in `pyproject.toml` to `0.1.0+hawkears.1`, then build with
`uv build --wheel`. A rebuilt wheel may have a different archive hash; update
`RUNTIME_SHA256` in `commands/birdcode_dependencies.py` after verifying it.

## Install and test locally

Install compatible torch, torchvision and torchaudio builds first, especially
for CUDA. For editable development, install both repositories in the same
virtual environment:

```sh
python -m pip install -e /path/to/BriteKit -e /path/to/HawkEars
hawkears init --dest /path/to/data-root --models birdcode --birdcode-archive /path/to/birdcode-both-scopes.zip --birdcode-wheel /path/to/sound_event_detection-0.1.0+hawkears.1-py3-none-any.whl
cd /path/to/data-root
hawkears analyze /path/to/test.wav --model-mode birdcode -o results
```

The CLI installs the verified runtime wheel with exact constraints for the
existing PyTorch package versions, including local CUDA version suffixes.
Incompatible dependency resolutions fail rather than selecting a different
PyTorch version. Pip can still update other dependencies and is not transactional.
The model installation starts only after pip succeeds.

If dependencies are managed separately, install the wheel yourself and pass
`--no-install-dependencies` to `init`. This also permits preparing model assets
without the BirdCODE runtime. The Python `initialize()` API and GUI never run pip.

Installation adds missing defaults while preserving existing YAML, taxonomy,
exclusions, occurrence files and model families. Verified repeated installations
skip model downloads. `--force` replaces only selected model bundles and still
preserves user resources. Model extraction, checksums and validation happen in
staging before replacing a model directory. Cancellation or validation failures
retain the previous model and manifest. A multi-family installation is atomic
per model directory, not across all families or Python dependencies.

## Publication handoff

The owner publishes all code and assets. The full model bundle is configured at
[birdcode-1.0.0](https://github.com/jhuus/HawkEars/releases/tag/birdcode-1.0.0),
with its SHA-256 pinned in `core/package_regions.py`. The patched runtime wheel
is hosted in the same release and pinned in `commands/birdcode_dependencies.py`.
Release declarations are:

* `PackageRegion.birdcode_bundle` in `core/package_regions.py`: model URL,
  SHA-256 and a stable bundle version, with default directory `data/ckpt-birdcode`.
* `RUNTIME_URL` and `RUNTIME_SHA256` in `commands/birdcode_dependencies.py`.

`hawkears init --models birdcode` uses the hosted model bundle and runtime wheel.
Local `--birdcode-archive` and `--birdcode-wheel` overrides remain available.
`--models both` additionally installs the standard HawkEars checkpoints.

For a wheel-based preview, build both checkouts with `uv build --wheel`, put
the HawkEars, BriteKit and patched runtime wheels in an empty folder, and run:

```sh
python packaging/birdcode/package_cli.py /path/to/wheels HawkEars-BirdCODE-CLI-preview.zip
```

Test the extracted preview in a fresh environment with
`python -m pip install -r requirements-birdcode.txt` and `python -m pip check`.
The model bundle is distributed separately.
