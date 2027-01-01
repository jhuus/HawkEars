![](images/HawkEars-Logo_Horiz_Descriptor_Full-Colour.png)

## Contents

- [Introduction](#introduction)
- [License](#license)
- [Installation](#installation)
- [Analyzing Recordings](#analyzing-recordings)
  - [Overview](#overview)
  - [Output Format](#output-format)
  - [Including or Excluding Species](#including-or-excluding-species)
  - [Location and Date Processing](#location-and-date-processing)
  - [Specifying Ensemble Size](#specifying-ensemble-size)
  - [Enabling or Disabling the Low-band Classifier](#enabling-or-disabling-the-low-band-classifier)
  - [Filtering for Songs](#filtering-for-songs)
- [Summarizing Analysis Output](#summarizing-analysis-output)
- [Command-line Options](#command-line-options)
- [Configuration](#configuration)
- [API](#api)
- [User Feedback](#user-feedback)

## Introduction
HawkEars detects animal sounds in audio recordings and helps you review the results. The [Canada / Northern USA catalog](install/canada/data/classes.csv) offers 431 targets across birds, amphibians and mammals. Global scope uses 11,560 BirdNET classes. The models you select determine which targets are supported.

The graphical interface provides a complete, project-based analysis workflow: select recordings and target species, run analysis, explore detections, and review them with spectrograms and audio playback. For larger datasets, saved review queues let you focus on a reproducible subset of detections. You can correct identifications and detection bounds, add notes, and export summary reports or audio labels. Projects retain analysis settings, results and review history so you can return to your work later.

HawkEars provides three interfaces:

- [Graphical user interface (GUI)](GUI.md) for managing projects, analyzing recordings, reviewing detections and exporting results.
- [Command-line interface (CLI)](#analyzing-recordings) for batch analysis and scripted workflows.
- [Application programming interface (API)](#api) for integrating analysis into Python programs.

This repository includes the source code and trained models, but not the raw data or spectrograms used to train them.

If you use HawkEars for your acoustic analyses and research, please cite as:
```
@article{HUUS2025103122,
title = {HawkEars: A regional, high-performance avian acoustic classifier},
author = {Jan Huus and Kevin G. Kelly and Erin M. Bayne and Elly C. Knight},
url = {https://www.sciencedirect.com/science/article/pii/S1574954125001311},
journal = {Ecological Informatics},
pages = {103122},
year = {2025},
issn = {1574-9541},
doi = {https://doi.org/10.1016/j.ecoinf.2025.103122},
}
```

This repository contains HawkEars 2.0 and later versions. Because version 2.0 was a complete rewrite, using all new code based on [BriteKit](https://github.com/jhuus/BriteKit/), we used a new GitHub repository. HawkEars 1.0, which is described in the paper referenced above, is still available [here](https://github.com/jhuus/HawkEars1/).

If you use BirdCODE-only or combined mode, also cite Fine, A., Hoffman, B., et al. (2026), [*BirdCODE: Detecting bird communication at scale*](https://doi.org/10.64898/2026.07.31.742086), bioRxiv. HawkEars supports both the regional and full versions of [Earth Species Project’s BirdCODE model](https://huggingface.co/EarthSpeciesProject/sed-birdcode).

## License
HawkEars is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.

BirdCODE attribution and full license texts are provided in the [third-party notices](install/canada/data/licenses/THIRD-PARTY-NOTICES.md). They are also included in the installed data and BirdCODE checkpoint archive.

The Canadian bird community tables are derived from checklists contributed by eBird participants and provided by the Cornell Lab of Ornithology. The [eBird Terms of Use](install/canada/data/community-v1/terms_of_use.txt) apply to these tables. Include those terms with any redistribution. Commercial use requires prior written permission from the Cornell Lab of Ornithology.

eBird Basic Dataset. Version: EBD_relSep-2024. Cornell Lab of Ornithology, Ithaca, New York. Sep 2024.

## Installation

HawkEars can use a [CUDA-compatible NVIDIA GPU](https://developer.nvidia.com/cuda/gpus) with a CUDA-enabled PyTorch installation, or Apple Metal acceleration on Apple silicon Macs such as those with M3 or M4 chips. For CPU-based inference in a pip installation, you can install OpenVINO with `pip install openvino` to improve performance.

The [Windows 2.3 installer](https://github.com/jhuus/HawkEars/releases/download/2.3.0/HawkEars-2.3.0-Windows-x64.exe) predates the global GUI. For the new workflow, use a build from this revision. The 2.3 shortcut opens a setup dialog on first launch to choose where to download model data. See the [GUI guide](GUI.md) for the project workflow. Note that the Windows installer does not install the CLI or API - just the GUI.

For a pip installation on Windows, macOS or Linux, use a [virtual environment](https://docs.python.org/3/library/venv.html) with Python 3.11 or newer. For BirdCODE, use Python 3.12 and follow the [BirdCODE installation instructions](#installing-birdcode-for-the-cli). For a standard installation including the CLI, GUI and API, run:

```
pip install hawkears
```
To upgrade an existing installation, type:
```
pip install --upgrade hawkears
```
On Apple silicon, we recommend macOS 14 or newer and Python 3.11–3.13 for Core ML. On Python 3.14, HawkEars uses PyTorch on MPS by default.

On macOS 14 or newer with native arm64 Python, BriteKit automatically installs TorchCodec for audio decoding. TorchCodec requires PyTorch 2.11 or later and shared FFmpeg libraries. HawkEars falls back to PyAV if TorchCodec is unavailable or cannot decode a recording.

For NVIDIA GPU acceleration in a Windows pip installation with Python 3.11–3.13, install the CUDA-enabled PyTorch packages. The following command uses the [official PyTorch 2.8.0 CUDA 12.8 wheels](https://pytorch.org/get-started/previous-versions/):
```
pip uninstall -y torch torchvision torchaudio
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```
Note that cu128 refers to CUDA 12.8.

The desktop app keeps data and preferences separate by major and minor version. On Linux, HawkEars 2.4 defaults to `~/.local/share/hawkears2.4` and stores preferences in `~/.config/HawkEars/HawkEars2.4.conf`. The GUI ignores the launch directory. A saved data directory or `HAWKEARS_DATA_DIR` overrides the default. Use a separate directory for each release series.

After installing with pip, either for a new or upgraded installation, initialize a working directory using the `init` command:
```
hawkears init
```
The default installation includes the HawkEars 2.4 main, low-band and songs-only models. Run the same command in your existing data directory after upgrading. It downloads missing or outdated bundles, verifies each archive against its SHA-256 digest and preserves existing settings. The songs-only files are installed in `data/ckpt-songs-only`. Use `--dest <path>` to specify an alternative location, then change to that directory before running CLI analysis.

### Installing BirdCODE for the CLI

BirdCODE requires Python 3.12 or newer in a virtual environment. Install
compatible torch, torchvision and torchaudio builds first, including the CUDA
builds if desired. The BirdCODE assets include both Canada/Northern USA and
Global outputs in one checkpoint. Analysis defaults to `--scope canada`, which selects the
regional BirdCODE head. Use `--scope global` for the original 9,422-label head.

The full dual-scope model bundle and verified runtime wheel download automatically.
Run:


```sh
hawkears init --models birdcode
hawkears analyze recordings -o results --model-mode birdcode
```

The CLI verifies the runtime wheel and installs its dependencies while pinning
your installed PyTorch package versions. If you manage dependencies yourself,
install the wheel with pip and use `--no-install-dependencies` instead.
The `hawkears[birdcode]` extra remains available when supplying the patched wheel
to pip. The Python initialization API does not install dependencies.

Installation preserves existing settings and data. Running it again skips
verified models; `--force` reinstalls selected models while preserving settings.
Use `--models both` to also install the regular HawkEars checkpoints. Legacy
regional archives and the private Linux transfer ZIP do not contain both scopes.
See [the packaging notes](packaging/birdcode/README.md) for preparation,
development installation and publication details.

### Choosing the analysis catalog

`--scope` selects output classes independently of the installed region and
`--model-mode`. The default is `canada`. Global analysis uses 11,560 BirdNET
classes in checkpoint order. Select BirdNET for complete coverage. HawkEars
and BirdCODE contribute only to their mapped classes.

```sh
hawkears analyze recordings --scope global --model-mode bn -o global-results
hawkears analyze recordings --scope global --model-mode he+bc+bn --threads 1 -o ensemble-results
```

Global labels default to eBird codes. Duplicate common names include the
BirdNET ID in brackets. For European Goldfinch, the label options are

| Option | Global output |
| --- | --- |
| `--label names` | European Goldfinch |
| `--label alt_names` | Carduelis carduelis |
| `--label codes` (default) | eurgol |
| `--label alt_codes` | BN-2922 |

If an eBird code is unavailable, `--label codes` falls back to the BirdNET ID.

Global ensembles use equal weights for available scores by default.
Global mode skips Canadian heuristics and does not support regional occurrence
or filelist options. A checkout with a pruned BirdCODE checkpoint can use the
full bundle installed in the platform data directory. See the
[global mappings](region-data/global/README.md) for coverage and proxies.

### Installing BirdNET for the CLI

Run `hawkears init --models birdnet` to download BirdNET+ Preview 3.1 from
Zenodo. Use `--model-mode bn` to analyze with BirdNET, or `--model-mode bc+bn`
if you have also installed BirdCODE. See the
[BirdNET model guide](region-data/canada/README.md#birdnet-preview-31) for
model and attribution details.

Use `--bn-overlap` to set the overlap between three-second BirdNET inputs to
0, 0.5, 1.0 (default) or 1.5 seconds. Smaller overlaps speed up analysis but
may reduce accuracy. This applies to BirdNET alone and in combinations.
For example, `hawkears analyze recordings --model-mode bn --bn-overlap 0.5`
uses a 2.5-second step between inputs.
Where inputs overlap, HawkEars averages BirdNET logits weighted by the
duration covering each frame, then converts back to probabilities before
calibration and blending. Frames covered by one input keep its score.
The manifest records the pooling method. Earlier BirdNET caches are
recomputed when you next analyze the audio.

### Launching the GUI

You can launch the GUI from the command-line on Windows, macOS or Linux as follows:
```
hawkears gui
```

Back up older projects before opening them. The GUI upgrades the project file
in place and keeps existing projects in Canada / Northern USA scope.
The default download provides HawkEars 2.4 checkpoints for full Canadian
coverage. Check target coverage before starting a run.

On **Project**, select **Canada / Northern USA** or **Global** and choose
target species. Preview coverage in **Edit species**. Global projects use the
worldwide BirdNET catalog without Canadian occurrence filtering or heuristics.

On **Analyze**, choose a model or combination under **Models**. The selection
is saved with the project and each run. Choose **Install BirdNET** or
**Install BirdCODE** when the selected model files are missing.

BirdCODE also needs the patched Python runtime. For a Python installation,
run `hawkears init --models birdcode --dest <data-directory>` in the same
environment used to launch the GUI. A standalone executable needs a build
that includes the BirdCODE runtime.

### Verifying a GUI release

Install the wheel in an environment with the patched BirdCODE runtime.
Use a separate data directory with HawkEars 2.4, BirdNET, full BirdCODE
and the default ensemble weights. From outside the checkout, run

```bash
python /path/to/HawkEars/tools/verify_gui_release.py <data-directory>
```

This checks target coverage for all seven model combinations in each scope,
analyzes the bundled Common Yellowthroat sample in temporary projects and
reopens each project to verify the detections. It downloads no models.

### Verifying frame caching

Run `python tools/verify_frame_cache.py <data-directory>` from the checkout
with all three model families installed. The check runs all seven model
combinations in each scope with one HawkEars network where applicable.
For a smaller check, add `--scope canada --mode he --models 4`.
Use `--recording <file>` to test a longer sample.

The tool copies the sample into a temporary directory, creates a cache,
lowers the threshold and checks that the cached detections, scores, class
order and coverage match fresh inference exactly. Timings include setup
and frame export. The first run may also include one-time library startup.
Cache sizes include the shared metadata for that configuration.

## Generating Teacher Targets

Generate BriteKit-compatible distillation targets for the segments and classes
in a training store (or a legacy training pickle with stable segment IDs):

```bash
hawkears teacher-targets training-store --db data/training.db \
  --model-mode hawkears+birdcode --dry-run

hawkears teacher-targets training-store --db data/training.db \
  --model-mode hawkears+birdcode -o teacher-targets
```

`--dry-run` checks that every segment resolves to a recording in the training
SQLite database and that every referenced audio file exists. It reports all
missing links/files without loading models, decoding audio, or creating output.
It checks recording IDs against the store when available. Run from the directory
where relative recording paths stored in the database resolve correctly.

By default the output follows the training store class order. Pass `--classes`
to select output columns in CSV `Code` order. Every segment keeps its original ID
and row order, including segments labeled with an unselected class. BriteKit maps
the teacher columns to student classes by code during multi-label training.
HawkEars uses stored spectrograms, which must match its checkpoint source
representation. BirdCODE (and BirdNET, when selected) uses database offsets to
score the corresponding audio clips, padding recording boundaries with silence.
Clips are scored independently, so context differs from full-recording analysis.
Recordings are decoded once per source file. `--db` is required for external model
families; HawkEars-only generation can use the stored spectrograms without it.

Regional calibration is applied before averaging the available model families,
with species-specific weights in multi-family modes. Each family defaults to weight 1.
Both commands read overrides from `hawkears.ensemble_weights_file`, which defaults
to `data/ensemble-weights.json` with a packaged regional fallback.
Occurrence filters, heuristics and detection cutoffs
are omitted. Missing coverage from every teacher is an error, rather than a
negative training label. Segment targets use normalized LSE over the combined
frame log odds, with `--lse-temp 0.5` by default. `--hard THRESHOLD` thresholds
segment and frame probabilities after combination and segment pooling.

Output is a new indexed BriteKit teacher-target store with float32 segment
probabilities, float16 frame probabilities, source/checkpoint fingerprints,
class codes, segment IDs, and inference metadata. Existing output directories
are preserved. Use `--checkpoints` to override the HawkEars checkpoint path;
external checkpoint paths and calibration come from configuration. `--cfg`,
`--data-root`, `--device`, and `--batch-size` are also supported. See
`hawkears teacher-targets --help` for all options.

## Analyzing Recordings

### Overview
To run analysis (aka inference) with the CLI, type:

```
hawkears analyze <input path> -o <output path> <additional options>
```

Available options are listed [below](#command-line-options), and you can view them by typing:

```
hawkears analyze --help
```

The input path can be a directory or a reference to a single audio file, but the output path must be a directory, where the output files will be stored. If no output directory is specified, output will be saved in the input directory. As a quick first test, try:

```
hawkears analyze recordings
```

This will analyze the recording(s) included in the recordings directory. The default output format is [Audacity](https://www.audacityteam.org/). So this example will generate a label file that you can view by opening the recording in Audacity, clicking File / Import / Labels and selecting the generated label file.

### Output Format

The `--rtype` option lets you specify Audacity, [Raven](https://www.ravensoundsoftware.com/), CSV or a combination. For example, to get Raven and CSV output, specify "--rtype raven+csv".

In Canadian scope, species are identified by default using [4-letter banding codes](https://www.birdpop.org/pages/birdSpeciesCodes.php), but common names can be shown instead using the "--label names" option. You can also specify "--label alt-names" for scientific names and "--label alt-codes" for 6-letter codes. The numeric suffix on each label is a confidence score; higher scores indicate stronger model predictions.

### Including or Excluding Species

By default, labels are generated for birds only. This is because amphibians, mammals and other classes are listed in `data/exclude.txt`, initialized from the [packaged exclusion list](install/canada/data/exclude.txt). You can use the --include or --exclude options to control which classes are included in the output. For example, if you are only interested in Ovenbirds and Tennessee Warblers, create a file called, for example, data/my_include.txt with those two names (one per line), and specify "--include data/my_include.txt".

### Location and Date Processing

In Canada scope, HawkEars uses location and date to filter species whose occurrence falls below `min_occurrence` (default 0.0002). With a location and no usable date, it uses the maximum occurrence over the year. Species without occurrence coverage pass through. Location never changes a detection to another species. When `save_rarities` is enabled, the separate rarity output keeps each filtered species and its score before location filtering. See the [command-line options](#command-line-options) for ways to supply locations and dates.

In Canada scope, any mode that includes HawkEars applies acoustic corrections and species-specific score adjustments. In combined modes these rules use the calibrated ensemble scores. A species with at least 24 frames above 0.85 can receive a boost within 15 seconds of those frames. Modes using only BirdNET, BirdCODE or both skip Canadian heuristics and the low-band classifier.

Set `heuristics_manager: null` under `hawkears` in YAML to disable Canadian heuristics, including the low-band classifier. Occurrence filtering, species selection and songs-only filtering remain independent. Cached scores and raw frame exports are unchanged.

When local occurrence filtering is unavailable or disabled, Canada-scope modes that include HawkEars also check the bird community. These checks use the bundled tables offline and run again on cache hits.

* Within each minute, up to three strongly detected birds can lower a weak, unlikely identification. Each companion needs strong evidence outside the candidate’s vocalization. Birds excluded from output can still provide this evidence.
* A recording date from metadata, settings or a recognizable filename lets seasonal evidence protect a plausible visitor. Without a date, the annual evidence must be stronger.
* For selected soundalikes, such as sapsuckers, two or more independent companions must agree on the preferred species. That species must already meet the detection threshold over at least 75% of the competing event. Separate calls can survive. No ID is created from checklist evidence alone.

For example, repeated Eastern Bluebird and Indigo Bunting detections can help resolve simultaneous Yellow-bellied and Red-naped Sapsucker predictions. A Red-naped prediction alone cannot create a Yellow-bellied detection.

### Specifying Ensemble Size

The `--models` option lets you set the number of models in the main ensemble, from 1 to 4. Fewer models make analysis faster but may reduce accuracy. The default is four models with CUDA, or two with CPU or Apple Metal (MPS) acceleration.

### Enabling or Disabling the Low-band Classifier

The low-band classifier runs only in Canada scope with HawkEars in the model selection, heuristics enabled and at least one of Ruffed Grouse or Spruce Grouse selected. Its scores can raise the main model score when they reach 0.80 for Ruffed Grouse or 0.85 for Spruce Grouse. These thresholds apply only to the auxiliary classifier. If you aren't interested in those, you can make inference run a little faster by specifying `--no-low-band` to disable the low-band classifier. The low-band classifier is disabled by default for CPU inference and enabled for CUDA or Apple Metal inference. Use `--low-band` to enable it for CPU inference.

### Filtering for Songs

Use `--songs-only` in Canada / Northern USA scope to suppress calls for the [162 supported birds](install/canada/data/songs-only.json). The option is off by default. Other species keep their usual detections. To compare results without repeating the main inference, run both commands on the same recordings.

```shell
hawkears analyze recordings --cache -o all-results
hawkears analyze recordings --cache --songs-only -o song-results
```

The song detector runs once per recording when a selected, supported bird reaches the minimum score and no valid song scores are cached. Lowering the threshold or adding species can qualify additional recordings. Updating the song model invalidates only its scores.

For each species, a frame must meet the main detection threshold, score higher for song than call, and reach the song threshold (0.50 for most species). HawkEars also keeps the adjacent quarter-second frame on either side if it meets the main threshold. Between two qualifying song frames, HawkEars also keeps up to one second of intervening frames if each meets the main threshold and scores higher for song than call. Retained frames keep their original confidence. The filter also applies to rarity labels. Raw `--rtype frames` exports are unchanged, and `--top` cannot be combined with `--songs-only`.

## Summarizing Analysis Output

The GUI provides [reports and exports](GUI.md#reports-and-exports) for analysis and reviewed results. For CLI output, use the following BriteKit command to generate summary reports. BriteKit is installed as a HawkEars dependency:

```
britekit rpt-labels --labels <label directory> --output <output directory> --min_score <threshold>
```

The optional `--min_score` argument excludes labels with lower scores. If omitted, the command uses BriteKit's configured threshold, which may differ from the threshold used for analysis. The output directory will contain three files:

* `classes.csv` with a `class` column and a `seconds` column, showing the number of seconds per class (species).
* `recordings.csv` with a `recording` column and a `classes` column, showing a list of classes (species) per recording.
* `details.csv` with a `recording` column and a column per class, showing the number of seconds per class per recording.

To use this command, the label directory must include either CSV or Audacity output.

## Command-line Options
The `analyze` command requires an input path, supplied either as a positional argument or with `--input`. Its options are:

* `--input <directory or file name>`
    * Path to input directory or recording.
    * May be abbreviated to -i. The -i or --input can also be omitted, as in "hawkears analyze input -o output".
* `--output <directory>`
    * Path to output directory. Defaults to input directory.
    * May be abbreviated to -o.
* `--min_score <value>`
    * Exclude output labels with scores lower than this. Defaults to 0.7.
    * May be abbreviated to -m.
* `--cfg <YAML file>`
    * Path to YAML file defining config overrides.
* `--cache`
    * Save and reuse frame scores in `HawkEars-cache` in the input directory or beside a single input file. Use this flag on both the first run and subsequent runs to try different thresholds or species selections. Each scope and model configuration uses a separate cache. New cache files store scores in float16 and reload them as float32. Rounding can change detections near a threshold. Existing float32 caches remain readable. Omit the flag to bypass the cache. The flag has no effect with `--top`.
* `--rtype <format type>`
    * Output format type. Options are "audacity", "csv", or "raven". Default="audacity". To get multiple output formats, specify "audacity+csv" for example. Only the first three characters are needed, so you could specify "aud+csv+rav" to get all three output formats.
* `--include <text file>`
    * List one class name or code per line. Analysis stops before processing recordings if any entry is unknown or unsupported by every selected model with positive weight. Single-family runs ignore ensemble weights. Without an include list, unsupported classes are skipped.
* `--exclude <text file>`
    * Path to text file listing common names of classes to exclude. If specified, include all other species. Review the default file in data/exclude.txt, and be sure to specify classes such as Noise and Other, which should always be excluded.
* `--seg <seconds>`
    * Specify this if you want fixed-length output labels. Otherwise, variable-length labels are generated. For each species, all model combinations use 75% of the highest frame score and 25% of the second highest in each window. The frames can be nonconsecutive. A one-frame window uses that frame as its pooled score.
    * In Canada, `--seg 4` automatically applies [window calibration](region-data/canada/README.md#four-second-window-calibration) after pooling and before the confidence threshold. The fit depends on the model combination and number of HawkEars models. BirdNET combinations require one-second overlap. Variable-length labels and frame exports are unchanged.
* `--min-label-length <seconds>`
    * Exclude variable-length labels shorter than this duration. Must be a positive multiple of 0.25 seconds and cannot exceed `--max-label-length`. Cannot be combined with `--seg`.
* `--max-label-length <seconds>`
    * Limit variable-length labels to this positive duration in seconds. Longer labels are split consecutively. Cannot be combined with `--seg`.
* `--start <seconds>`
    * Specify this if you want analysis to start somewhere other than the start of the recording. For example, specify `--start 10` to start 10 seconds into the recording. Time notation is also accepted: `--start 1:11` skips the first 71 seconds.
* `--filelist <CSV file>`
    * Provide CSV columns `filename`, `latitude`, `longitude` and `recording_date` (YYYY-MM-DD), or use `region` instead of the coordinate columns. File paths may be absolute or relative to the input directory. Bare filenames must be unique within the input; use `./filename` to select a file at the input root when its name is ambiguous. Only recordings listed in the CSV are analyzed.
* `--region <code>`
    * The code can be any eBird county code or prefix. For example, CA-ON-OT is Ottawa, CA-ON is Ontario and CA is Canada. It's best to provide a specific county when possible.
* `--lat <value>`
    * The latitude. Supply `--lon` as well. A supplied `--region` takes precedence over coordinates. Add `--date` for seasonal filtering.
* `--lon <value>`
    * The longitude. Supply `--lat` as well. A supplied `--region` takes precedence over coordinates. Add `--date` for seasonal filtering.
* `--date <argument>`
    * The argument can be a date in YYYY-MM-DD, YYYYMMDD or MMDD format, or the word "file". If the latter is specified, HawkEars will get dates from the file names, where the date can occur anywhere in the file name in YYYY-MM-DD or YYYYMMDD format.
* `--threads <value>`
    * Number of recordings that will be processed at the same time. Defaults to 3.
* `--models <value>`
    * HawkEars analysis uses an ensemble of up to 6 main models (neural networks). Specify a smaller value here for faster performance but slightly reduced accuracy. The default is 6 with CUDA, or 3 with CPU or Apple Metal acceleration.
* `--label <value>`
    * Field used to identify species in output labels.
    * Valid values are "codes" (default, species codes in Canada and eBird codes where available globally), "names" (common names), "alt-codes" (eBird codes where available in Canada, otherwise species codes, and BirdNET IDs globally) and "alt-names" (scientific names).

The following are "flag" options, which are used with no corresponding parameter:

* `--recurse`
    * If specified, process sub-directories of the input directory.
* `--top`
    * Analyze only the first window of the first recording (3 seconds by default), beginning at `--start` or 0. Show up to 10 peak scores. All models in an ensemble share the same clip and the ranking uses combined frame scores. Scores can differ from full analysis because the models have no surrounding audio. Labels cover only the preview and use recording-relative timestamps. Incompatible with `--rtype frames` and `--songs-only`.
* `--debug`
    * If specified, turn on debug logging.
* `--low-band`
    * Enable the low-band classifier in Canada modes that include HawkEars. Canada modes without HawkEars ignore this flag.
* `--no-low-band`
    * If specified, disable the low-band classifier used to detect low-frequency Ruffed Grouse drumming and Spruce Grouse wing beats.
* `--songs-only`
    * [Filter supported Canadian birds to songs](#filtering-for-songs). Other species are unaffected.
* `--quiet`
    * If specified, suppress most console output.
* `--help`
    * Show command usage and available options, then exit.

### Timing analysis runs

Unless `--quiet` is set, `hawkears analyze` reports four measurements for a successful run.

- **Initialization time** covers analyzer setup, file discovery and loading models on all workers.
- **Inference time** measures wall-clock time from when all workers are ready until the last recording finishes. It includes decoding, preprocessing, model execution, heuristics and per-recording output. First-use work such as lazy compilation is included.
- **Processing speed** divides the audio seconds analyzed by inference seconds. A speed of 100x means one second of wall time per 100 seconds of audio. Each recording counts once, even in combined mode. Skipped files and audio before `--start` are excluded. Standalone BirdCODE and BirdNET durations are rounded to the frame grid.
- **Elapsed time** covers initialization, inference and final work such as writing the combined CSV. It excludes Python startup and initial command-line parsing.

## Configuration
HawkEars is based on [BriteKit](https://github.com/jhuus/BriteKit/) and extends its [YAML](https://yaml.org/)-based configuration system. The `analyze` command reads `yaml/default.yaml` from the working directory, falling back to the [packaged defaults](install/canada/yaml/default.yaml). It then applies [CPU overrides](install/canada/yaml/default-cpu.yaml) for CPU inference or [Apple Metal overrides](install/canada/yaml/default-mps.yaml) for Metal inference, again preferring files in the working directory.

On MPS, HawkEars uses Core ML by default, including for low-band and songs-only models. This requires Apple Silicon, macOS 14 or later, and matching `.mlpackage` directories beside the checkpoints. Set `infer.coreml` to `false` in your MPS or per-run YAML to use PyTorch MPS instead. BirdCODE and BirdNET always use PyTorch on MPS, including in combined runs.

Any parameters in the audio, infer or misc groups override corresponding BriteKit defaults. The hawkears group contains HawkEars-specific parameters.

For settings in the audio, infer and misc sections, refer to the [BriteKit documentation](https://github.com/jhuus/BriteKit/blob/master/config-reference.md). Common HawkEars-specific settings are listed below. See [HawkEarsConfig](src/hawkears/core/config.py) for all fields; the YAML files override its base defaults.

* `filelist`
    * Default value for `--filelist`; see its CSV format under [command-line options](#command-line-options).
* `date`
    * Default value for `--date`. YYYY-MM-DD, YYYYMMDD, MMDD or "file" to extract from file names.
* `latitude`
    * Default value for the `--lat` option.
* `longitude`
    * Default value for the `--lon` option.
* `region`
    * Default value for the --region option. eBird county code or prefix, e.g. CA-ON (Ontario) or CA-ON-OT (Ottawa).
* `min_occurrence`
    * Ignore species if occurrence less than this for location/week. Default = .0002.
* `include_list`
    * Default value for the --include option.
* `exclude_list`
    * Default value for the --exclude option.
* `save_rarities`
    * If true, save low-occurrence detections separately when occurrence filtering is active: Audacity labels in a `rarities` directory and CSV detections in `rarities.csv`. The supplied YAML defaults set this to true.
* `low_band_classifier`
    * If true, use the low-band classifier in addition to the main classifier. The low-band classifier detects low-frequency Ruffed Grouse drumming and Spruce Grouse wing beats. Enabled by default for CUDA and Apple Metal; disabled for CPU inference.
* `min_label_length`
    * Default value for `--min-label-length`. Default = null (no minimum).
* `max_label_length`
    * Default value for `--max-label-length`. Default = null (no maximum).

You should not make changes to any of the default YAML files described above. To apply your own overrides, create a file such as yaml/settings.yaml. Then in the analyze command specify `--cfg yaml/settings.yaml`. Explicit command-line options take precedence over YAML settings. For example, you could use a custom YAML file like this so you do not have to set these options at the command-line every time:

```
infer:
  max_models: 2
hawkears:
  low_band_classifier: false
  latitude: 45.4321
  longitude: -80.0000
  date: file
```

## API
The HawkEars API allows you to call the analyze command from Python like this:

```
import logging
import britekit as bk
import hawkears as he

print(f"HawkEars version={he.__version__}")
bk.util.set_logging(level=logging.INFO, timestamp=False)
he.commands.analyze(
    input_path="my_input_dir",
    output_path="my_output_dir",
    max_models=3,
    quiet=True,
)
```

The [analyze function](src/hawkears/commands/_analyze.py) documents all parameters. Pass `return_results=True` to receive an [AnalysisResult](src/hawkears/core/analysis_result.py) containing structured detections, and `rtype=None` to disable label-file output. A `progress_callback` can receive progress updates. Use `data_root` to select an initialized working directory explicitly; otherwise analysis uses the current directory.

## User Feedback
If you have any problems during installation or usage, please [open an issue](https://github.com/jhuus/HawkEars/issues). We would also appreciate any enhancement requests or examples of false positives or false negatives, which can also be posted as issues, or in an email to jhuus1 at gmail dot com.
