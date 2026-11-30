# Local BirdCODE release preparation

Use Python 3.12 or later. The HawkEars and BriteKit builds must include the
BirdCODE integration. Prepare the model archive from the HawkEars checkout:

```sh
python scripts/prune_birdcode.py --output /path/to/pruned-birdcode
python scripts/package_birdcode.py --checkpoint /path/to/pruned-birdcode --output /path/to/birdcode-canada-v3.zip
```

The build uses the checkpoint and mapping recorded in the Canadian mapping.
The packager checks the stored label and backbone configuration hashes and
adds the third-party notices. Keep the generated `.zip.sha256` beside the ZIP.
The model archive belongs with release assets. The license files in
`install/canada/data/licenses/` also go into the HawkEars wheel.

For the local loader wheel, start from Earth Species Project's
`sound-event-detection` commit `617c6408fdd1b56c3873ef2d17006ffbaee61783`.
Apply [the offline loader patch](sound-event-detection-offline.patch) in that
source tree. Set the wheel build's version in `pyproject.toml` to
`0.1.0+hawkears.1` to distinguish it from the upstream wheel, then build with
`uv build --wheel`. The upstream license is included in the resulting wheel.
With that wheel in the current directory, pass the local requirements file to
`python -m pip install -r /path/to/HawkEars/requirements-birdcode.txt`. For
development, add `-e /path/to/HawkEars -e /path/to/BriteKit` to that command.

Install into a fresh data root, then run inference from that directory:

```sh
hawkears init --dest /path/to/data-root --models birdcode --birdcode-archive /path/to/birdcode-canada-v3.zip
cd /path/to/data-root
hawkears analyze /path/to/test.wav --model-mode birdcode -o results
```

`--models both` installs the standard HawkEars checkpoints as well. Once a
BirdCODE release asset has a stable URL and checksum, set the regional
`birdcode_bundle` in `package_regions.py`. The existing `--models birdcode`
and `--models both` selection
can then use the hosted asset without an archive argument.
