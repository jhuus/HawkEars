# Canadian model mappings

## BirdCODE

Edit `birdcode-mapping.json` here and copy it to
`install/canada/data/birdcode-mapping.json` in the repository. HawkEars ships the
latter with its Canadian resources and copies it to `data/` during initialization.
Bump `mapping_version` when the mapping changes.

The `classes` keys are stable HawkEars model codes. Each `labels` entry is a
literal label in the specified BirdCODE checkpoint. `direct` uses one label's
score. `maximum` uses the highest score across the listed labels. Only entries
with `enabled: true` provide BirdCODE scores. Legacy proxies are enabled for
evaluation in HawkEars. The Rooster candidate proxy uses the Red Junglefowl
label for evaluation on domestic roosters. Unmapped birds and the listed
non-bird codes have no BirdCODE score.

The mapping was checked against the full 404-class HawkEars list and the
BirdCODE label file at the revision recorded in the JSON. `CASJ` (California
Scrub-Jay) and `WECE` (Western Cattle-Egret) are enabled for the Canadian
pre-release HawkEars ensemble and are expected to remain supported as it evolves.
The shipped HawkEars 2.3 class catalog predates these entries. Consumers should
resolve HawkEars codes against the active model's class list before using the
mapping.

## Model modes

`hawkears analyze` defaults to `--model-mode hawkears`. Use `he`, `bc`, and `bn`
to select HawkEars, BirdCODE, and BirdNET. Join them with `+` in any order.
`hawkears`, `birdcode`, and `birdnet` are also accepted, and `combined` means
`he+bc`. Install the optional BirdCODE dependencies and place the pruned
checkpoint in `data/ckpt-birdcode` for modes that use BirdCODE.

```
hawkears analyze recordings -o birdnet-results --model-mode birdnet
hawkears analyze recordings -o he-bn-results --model-mode he+bn
hawkears analyze recordings -o all-results --model-mode he+bc+bn
```

Combined modes use the relative weights in [ensemble-weights.json](ensemble-weights.json).
Each class code maps to overrides for `hawkears`, `birdcode` or `birdnet`. An
omitted weight defaults to 1. Zero excludes that family for the class. For each
frame, the weighted mean uses only available scores. Single-family modes ignore
the file. An empty `weights` object gives all families equal weight.

For Western Cattle-Egret (WECE), HawkEars and BirdCODE contribute in a 1:3
ratio. BirdNET has zero weight in combined modes.

For Canadian 2.4 mammals, the HawkEars to BirdNET ratios are 3:1 for Coyote,
5:1 for Red Fox and 10:1 for Eastern Gray Squirrel. Other mapped mammals have
zero BirdNET weight in combined modes. Striped Skunk has no BirdNET label.
These provisional weights were selected using recording-level peaks at 0.70
on paired mammal exports. Other-folder detections were a proxy for false positives.

For Canadian amphibians, the HawkEars to BirdNET ratios are 2:1 for Wood Frog,
3:1 for American Toad, Boreal Chorus Frog and Gray Treefrog, 5:1 for American
Bullfrog and Spring Peeper, and 10:1 for Northern Leopard Frog. The other eight
amphibians use HawkEars alone in combined modes. These ratios were selected
using the same 0.70 threshold on 6,557 paired amphibian recordings.

The wheel bundles this file directly. Initialization copies it to
`data/ensemble-weights.json` and preserves existing local edits. Both `analyze`
and `teacher-targets` use the packaged default when the local copy is absent.
Set `hawkears.ensemble_weights_file` in YAML to select another file relative to
the data root or by absolute path. Output manifests record the applicable overrides.

HawkEars applies the regional heuristics once to the resulting map before class
and occurrence filtering. The low-band heuristic uses its optional auxiliary
grouse checkpoint in any mode when enabled and installed. Use `--threads` to set
the maximum concurrent recording workers. Each worker loads the selected models.

For the five final HawkEars 2.4 checkpoints, pass
`--cfg region-data/canada/hawkears-2.4-calibration.yaml` in modes that include
HawkEars. This selects all five models and applies Platt scaling once to their
averaged 4 Hz probabilities. Keep all five models enabled with this fit.
The earlier prerelease configuration is for the six-model ensemble only.

Use `--rtype frames` to inspect the 4 Hz scores and coverage masks after the
configured frame scaling and before heuristics and detection filtering.

### Four-second window calibration

This feature requires BriteKit with 75/25 window pooling. Older builds that
only support log-sum-exp pooling must be updated.

With `--seg 4` in Canada, HawkEars applies a second calibration to the pooled
window score. Existing frame scaling, ensemble weighting and heuristics stay
in place. Variable-duration labels, frame exports and cached frames are
unchanged. You can reuse the same cache when switching label durations.

The [parameter table](../../install/canada/data/window-calibration.json) covers
19 configurations. HE, HE+BN, HE+BC and HE+BN+BC each have a separate fit for
one, two, three or four HawkEars checkpoints. BN and BN+BC each have one fit.
BC alone keeps its pooled score. HE means HawkEars, BN means BirdNET and BC
means BirdCode. For example, a pooled score of 0.75 becomes about 0.491 for
one HE model and 0.666 for four HE models.

For each species, take 75% of the highest frame score and 25% of the second
highest. Use the available frames in a short final window, including the
single score when only one frame remains. For a positive pooled score `p`,
the non-identity fits use
`sigmoid(slope * logit(clip(p, 1e-7, 1 - 1e-7)) + intercept)`.
Apply the confidence threshold to this unrounded result. Zero and masked
scores stay unchanged. The analysis manifest records the selected fit as
`window_platt` when generating calibrated labels.

The fits give equal weight to CombinedTestBig, NewEngland1 and Powdermill
using HE 2.4 and the standard Canadian settings. BirdNET used one-second
overlap. Other BirdNET overlaps, HE counts outside 1–4, other window lengths
and global scope retain the original pooled scores. Custom frame scaling or
ensemble weights can change calibration quality. A common threshold can
still give different precision across recordings and model combinations.

### Audio processing

All modes use BriteKit to decode recordings. Combined modes share decoded PCM
across families, which then apply their own channel processing and resampling.

### Offline BirdCODE bundles

`scripts/prune_birdcode.py` includes the pinned ConvNeXt architecture settings
in `convnext-config.json`. To upgrade an existing bundle, copy that file to its
root alongside `config.json`. The model weights can be reused.

Bundles with this file require a `sound-event-detection` loader that accepts
`backbone_config_path`. See the [packaging notes](../../packaging/birdcode/README.md)
for the compatible loader wheel and the optional `hawkears init` install.

## BirdNET Preview 3.1

Install BirdNET directly from the pinned Zenodo release:

```sh
hawkears init --models birdnet
hawkears analyze recordings -o birdnet-results --model-mode bn
```

The installer verifies the FP32 TorchScript checkpoint, matching label CSV, and
terms of use before activating them under `data/ckpt-birdnet/`.
See the [BirdNET+ Developer Preview terms of use](https://zenodo.org/records/20703646/files/TERMS_OF_USE.txt?download=1)
for attribution and use conditions. BirdNET uses HawkEars' existing runtime.
With BirdCODE also installed, use `--model-mode bc+bn` to combine them.
To use a different directory, set `hawkears.birdnet_checkpoint` in the YAML
configuration.

`birdnet-mapping.json` covers the 435-class Canadian 2.4 catalog. Its installed
copy is `install/canada/data/birdnet-mapping.json`. Keep both copies in sync and
bump `mapping_version` when the mapping changes.

The mapping records the local FP32 checkpoint and label CSV from the
[Preview 3.1 release](https://zenodo.org/records/20703646), with a SHA-256 digest
for each. Each label entry records the BirdNET label ID, zero-based model output
index, and scientific name. Before using an index, check it against the pinned
label file and resolve the HawkEars code against the active class catalog.

Exact scientific names and confirmed aliases are enabled. Candidate proxies
record the available BirdNET label for review and are disabled. Unmapped classes
have an empty label list. Both disabled states represent missing BirdNET coverage.

The Canadian `birdnet_platt_*` defaults were fitted on three-second windows
from CombinedTestBig, NewEngland1 and Powdermill using probability averaging
and 1.5 seconds of overlap. They remain provisional. Inference now defaults
to one second of overlap. For frames covered by multiple BirdNET inputs,
HawkEars averages logits with real-audio duration weights, then converts
back to probabilities before class mapping and Platt scaling.
`scripts/calibrate_birdnet.py` validates the checkpoint and label file against the
mapping, then writes the fitted parameters and five-fold results grouped by
recording source. Use `--overlap-seconds` when fitting a different overlap.

To reproduce the original zero-overlap baseline, use these YAML overrides:

```yaml
hawkears:
  birdnet_overlap_seconds: 0.0
  birdnet_platt_slope: 0.5181
  birdnet_platt_intercept: -0.6354
  birdnet_platt_epsilon: 1.0e-7
```
