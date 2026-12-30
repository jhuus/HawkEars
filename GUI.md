# HawkEars Graphical User Interface (GUI)

## Contents

- [Overview](#overview)
- [Projects](#projects)
- [Analyzing Recordings](#analyzing-recordings)
- [Results](#results)
- [Review Queues](#review-queues)
  - [Common Sampling Parameters](#common-sampling-parameters)
  - [General Review Strategies](#general-review-strategies)
  - [Presence Strategies](#presence-strategies)
  - [Coverage and Calibration Strategies](#coverage-and-calibration-strategies)
  - [Review Order and Confirmation](#review-order-and-confirmation)
- [Reviewing Detections](#reviewing-detections)
- [Reports and Exports](#reports-and-exports)

## Overview

The HawkEars GUI provides a project-based workflow for analyzing recordings, reviewing detections, and exporting reports and labels.

This guide describes the current source build. The [Windows 2.3 installer](https://github.com/jhuus/HawkEars/releases/download/2.3.0/HawkEars-2.3.0-Windows-x64.exe) predates the global GUI. For a Python installation, run `hawkears init` to set up a new data directory and `hawkears gui` to launch. Full coverage of the 431 Canadian targets requires HawkEars 2.4 checkpoints. The default setup includes the 2.4 main, low-band and songs-only models. When upgrading, select your existing data directory in setup to install missing or outdated bundles.

**Upgrading from HawkEars 2.3?** When 2.4 finds projects it can copy, it offers to copy them on startup. Select the projects you want and choose **Copy projects**. If you skip this step, choose **Copy projects from HawkEars 2.3…** from the sidebar project menu or the File menu. Use **Add projects…** for files outside the old projects folder and recent projects list.

Copies go into the 2.4 projects folder and appear in Recent projects. Existing files are never replaced. The copies include analysis results and reviews. Both versions still use the original audio files, so keep those in place. Changes to a project in one version do not sync to the other.

**Back up older projects before opening them directly.** HawkEars upgrades the file in place. Projects created before scope selection retain Canada / Northern USA scope. Keep the backup if you need to return to an earlier release.

A HawkEars project is stored in a `.hawkears` file. The project contains settings, analysis runs, detections, review queues and review history. It does not contain copies of the audio recordings, so do not move or delete the recordings after adding their directory to a project.

![Opening or creating a project](images/GUI-WelcomePage.png)

## Projects

Create or open a project from the Welcome page, File menu or project menu in the sidebar. On the Project page:

* Choose **Canada / Northern USA** (the default) or **Global** under **Analysis scope**. Global uses the worldwide BirdNET catalog and disables regional occurrence filtering and Canadian heuristics.
* Select the target species. These are the species that HawkEars will include in its analysis results.
* Select the directory containing the recordings.
* Enable recursion if recordings in subdirectories should also be analyzed.

Changing scope clears the species selection and location settings. The recording directory and subdirectory setting stay in place. Once the project contains runs or detections, the scope is locked. To use a different scope, choose **File → New project…**, select the scope and choose the recording directory.

**Edit species** lets you search by common or scientific name, species code, eBird code or global BirdNET ID. Complete codes take precedence over partial matches. Choose **All**, **Birds only**, **Amphibians only** or **Mammals only** under **Group**. Combine this with **Selected only** and the coverage filter to narrow the list. **All** includes other global classes such as insects and reptiles. **Select visible**, **Select supported** and **Clear visible** apply to the filtered rows and preserve hidden selections. Preview coverage for any model combination, including optional models before installation. Choose the models to run on **Analyze**.

Global projects refresh catalog names when you open them. You can search for **Moose** or **Alces alces**. If several classes share an English name, use the BirdNET ID shown in brackets to distinguish them. Where no English name is available, the catalog displays the scientific name.

For a first global survey, choose **Global**, open **Edit species**, preview **BirdNET** and choose **Birds only** under **Group**. Click **Select supported** and **Save**. Choose the recordings directory, then select **BirdNET** on **Analyze**. To include non-bird classes, choose **All** before selecting targets.

![Filtering the worldwide catalog and previewing coverage](images/GUI-SpeciesDialog.png)

**Import species list** accepts one identifier per line in a text file or a CSV. The picker checks columns in this order, using the first nonempty value per row. It accepts `birdnet_id`, `species_code`, `ebird_code`, `scientific_name`, `common_name`. The `birdnet_id` column also accepts the catalog header `BirdNETID` and numeric IDs such as `2922` for `BN-2922`. Review unmatched or ambiguous entries before adding matches to your current selection. Click **Save** to apply the selection to the project.

Each analysis run stores a snapshot of its settings and target species, so you can change project settings and run another analysis without overwriting earlier results.

![Global project settings](images/GUI-ProjectPage.png)

## Analyzing Recordings

The Analyze page provides the main inference settings:

* **Minimum score** excludes detections below the specified score.
* **Songs only** is available in Canada / Northern USA projects and starts unchecked. In **Project → Edit species**, the **Songs only** column marks the 162 supported birds with **Yes**. The filter suppresses calls for these birds and leaves other species unchanged. Retained frames keep their original confidence. The project saves this option, and resumed runs use their original setting.
* **Models** selects HawkEars, BirdCODE, BirdNET or any combination of the three.
* **BirdNET overlap** sets the overlap between three-second BirdNET inputs to 0, 0.5, 1.0 (default) or 1.5 seconds. Smaller overlaps speed up analysis but may reduce accuracy. This setting is available whenever the selected models include BirdNET.
* **HawkEars models** selects one to four networks when HawkEars is included. More models generally improve accuracy but take longer.
* **Worker threads** controls how many recordings are processed at the same time. Increasing this value can improve throughput, but also increases memory use.
* **Label format** selects variable-length or fixed-length labels.
* **Fixed segment length** when fixed-length labels are selected.
* **Minimum variable label length** to filter out very short labels when variable-length labels are used. Labels may be as short as .25 seconds, and in some cases labels that short have an above-average false positive rate.
* **Maximum variable label length** to limit the length of variable-length labels. Longer labels are split, not filtered out.

**Cache inference results** is on by default and saved per project. It stores frame scores in `HawkEars-cache` in the recording directory. Change the threshold or target species to reuse scores for unchanged recordings. Each scope and model combination has its own cache. Turn the option off to bypass the cache without deleting it.

For a quick check, run the same directory twice with different minimum scores. The second run should report cached scores. New or modified files still need inference. HawkEars checks the relative path, file size and modification time. Clear the cache if you replace audio while preserving all three. Selecting Ruffed Grouse or Spruce Grouse for the first time can require an additional low-band analysis.

To compare all detections with songs, leave caching enabled and run once with **Songs only** off, then again with it on. The second run reuses the main scores and adds song scores only for recordings where a selected, supported bird reaches the minimum score. Changing targets or lowering the score can trigger song analysis for additional recordings. **Needed** allows for every recording that might need song scores, so actual disk use can be lower.

The sidebar shows **Cache used** across all configurations, **Needed** for additional uncached recordings before compression, and **Disk free** on the recording drive. A dash means the value is unavailable. Choose **Clear cache…** from the project menu to remove cached scores for all projects sharing that recording directory. Recordings and saved results are preserved.

Before a new run, HawkEars checks the installed models against your target species. Each species needs at least one selected model with a positive weight. Adding a model can change the weights. Choose **View species** to see unsupported targets, then change models or confirm their removal from the project selection. Previous runs retain their original species and settings. Resume checks those saved selections separately.

Use **Install BirdNET** or **Install BirdCODE** for missing model files. BirdCODE also requires its patched Python runtime. Choose **View details** for setup instructions and **Check again** after a repair. You can still import results while a model is unavailable.

Global BirdCODE needs the full 9,422-label checkpoint. A regional checkpoint alone works only in Canada / Northern USA scope. Install the full model before resuming a global BirdCODE run.

In Canada / Northern USA scope, location and date information enables geographic occurrence filtering. You can provide one location for all recordings using coordinates or an eBird region, or use a CSV file with per-recording values. The CSV file must include `filename`, `latitude`, `longitude` and `recording_date` columns.

Without active local occurrence filtering, Canada / Northern USA runs that include HawkEars use [bird community checks](README.md#location-and-date-processing) automatically. Strong companion birds can help discount unlikely identifications or resolve overlapping soundalikes. The checks use local data and work with existing frame caches. In combined modes, the checks use the ensemble scores. Global runs and modes without HawkEars skip Canadian heuristics and the low-band classifier.

If you click **Cancel** during an analysis run, recordings already in progress will finish and their detections will be saved, but no additional recordings will be started.

The sidebar shows CPU and GPU temperatures below memory usage. You can enable
either temperature limit before starting or resuming analysis. If either limit
is reached, HawkEars finishes active recordings and waits to start new ones.
Analysis resumes when every component with an enabled limit has cooled to at
least 5 °C below its limit. If a monitored sensor stops reporting during a run,
HawkEars waits for readings to return. You can cancel the run or choose
**Disable missing limits** to continue with the remaining limits.

Each limit is available only when its sensor is readable. Linux uses CPU
temperature sensors exposed by the kernel. On Windows, CPU readings require
[LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor)
to be running with its web server listening locally at `127.0.0.1:8085`.
On Apple Silicon,
CPU and MPS GPU readings require [macmon](https://github.com/vladkens/macmon).
Intel Macs can use [osx-cpu-temp](https://github.com/lavoiesl/osx-cpu-temp)
for CPU readings.
CUDA GPU readings use the NVIDIA driver's `nvidia-smi` utility. HawkEars
detects these providers automatically when present. Limits are off when
HawkEars starts and can be set for the current application session.

You can also import Audacity or CSV output created by the HawkEars command-line interface using **Import analysis results**. Imports keep only selected project targets. Before reimporting corrections or manual annotations, include those species in the target selection. Global imports accept eBird codes, BirdNET IDs, scientific names and common names. If a name matches several classes, use a unique code or the full name with its bracketed BirdNET ID.

![Analysis settings for global scope](images/GUI-AnalyzePage.png)

In Canada / Northern USA projects, click **Configure location** to choose a region, coordinates or a file list.

<p align="left">
  <img src="images/GUI-LocationDialog-eBird.png" width="500">
  <img src="images/GUI-LocationDialog-LatLon.png" width="500">
  <img src="images/GUI-LocationDialog-FileList.png" width="500">
</p>

After an interruption, reopen the project and choose the incomplete run under **Previous runs**. Resume uses the saved models, targets and inference settings. Completed recordings are skipped. You can adjust the worker count and cache option before resuming.

**Manage runs** shows each run’s scope, model combination and saved settings. You can also rename or delete a run.

**Previous runs** shows initialization time, inference time and processing speed for measured runs. Speed divides the duration of processed audio by inference time. A speed of 10× means one minute of inference processed ten minutes of audio. Resuming adds the new measurements to the earlier totals. Elapsed time includes the gap between attempts, while inference time excludes it. Older projects retain their history and show timing only for recordings measured after the upgrade.

![Saved runs and processing times](images/GUI-ManageAnalysisRuns.png)

## Results

The Results page displays detections from an analysis run or review queue. **Time of day** is calculated from the recording timestamp, and is shown as `—` when no usable start time is available. **Detection offset** is the detection's position relative to the start of its recording. Results can be filtered by text, species and review status. Search for a common or scientific name, an exact species or eBird code, or a BirdNET ID. Hover over a species to see its identifiers. Filters apply across all pages. Click a column heading to sort all matching detections in a run. Use **Previous page** and **Next page** to browse the matches.

Click **Review displayed results** to review matches across all pages. Review begins with the selected row, or the first displayed result if no row is selected. You can also double-click a row to begin there.

For a small analysis you may review all detections directly. For a large analysis, create a review queue to select a smaller, reproducible subset.

![Filtering detections](images/GUI-ResultsPage.png)

## Review Queues

A review queue samples detections for one species from one analysis run. Queue membership and its original sampling order are saved in the project, so a review can be stopped and resumed later.

![Creating a review queue](images/GUI-ReviewQueueDialog.png)

### Common Sampling Parameters

The following parameters apply to every sampling strategy:

* **Species** selects the species whose detections will be sampled. Use separate queues for different species.
* **Minimum score** excludes lower-scoring detections. It cannot be lower than the minimum score used for the analysis run.
* **Maximum per recording** limits the number of selected detections from any one recording.
* **Minimum spacing** prevents selected detections in the same recording from starting too close together. For example, a value of 15 seconds ensures that selected start times are at least 15 seconds apart.

Location and date strategies require the corresponding metadata for the selected species. Time-of-day sampling can also use timestamped recording names. When creating several queues together, only strategies available for every selected species appear.

Some strategies display additional parameters:

* **Total sample size** is the target size for a random sample.
* **Random seed** makes random sampling reproducible. The same candidates, settings and seed produce the same queue.
* **Score band width** divides the score range from the minimum score to 1.0 into bands.
* **Maximum per score band** limits selections from each score band.
* **Maximum per location and date** limits selections within each location/date group.
* **Percentile points per recording** specifies how many positions across each recording's score distribution are sampled.
* **Time-of-day bins** divides the 24-hour day into equal periods.
* **Maximum per time bin** limits selections within each time-of-day period.

### General Review Strategies

* **Highest score first** selects the highest-scoring eligible detections within each recording, then presents the queue from highest to lowest score.
* **Chronological by recording** selects the earliest eligible detections within each recording and orders them by recording name and start time.
* **Reproducible random sample** shuffles candidates using the random seed, then selects up to the total sample size while enforcing the per-recording and spacing limits.

### Presence Strategies

These strategies are useful when the main question is whether the target species is present at a site, date or recording. Recordings with no specified location are treated as being at the same unknown location.

* **Recordings with most detected time** ranks recordings by the total unioned duration of their detections. Overlapping detections are not counted twice. Eligible detections are presented chronologically within each recording.
* **Recording with highest score per location** selects the recording containing the strongest detection at each location, then selects its strongest eligible detections.
* **Recording with most detections per location** selects the recording with the largest number of candidate detections at each location.
* **Recording with highest summed score per location** selects the recording whose candidate scores have the largest sum at each location.
* **Earliest dates by location** orders recordings from the earliest available date within each location, selecting strong eligible detections from each recording. Detections without a usable date are omitted.
* **Highest scores for each location and date** groups candidates by location and date, then selects the strongest detections in each group up to the specified group maximum.
* **Earliest detections for each location and date** estimates the time of each detection from the recording date/time and detection offset, then selects the earliest detections in each location/date group. Candidates without a usable date and recording time are omitted.

### Coverage and Calibration Strategies

These strategies distribute review effort across scores, recordings, locations or time periods instead of concentrating only on the strongest detections.

* **Evenly across score bands** divides the eligible score range into bands and samples from the bands in rounds. It prefers different recordings within each band and stops at the maximum per band.
* **Score percentiles within each recording** selects detections nearest evenly spaced points in each recording's score distribution. For example, five points target the minimum, 25th percentile, median, 75th percentile and maximum, subject to spacing and per-recording limits.
* **Coverage across location and date** groups detections by location and date and samples the groups in rounds. It prefers recordings with fewer selections and stops at the maximum per location/date group.
* **Coverage across time of day** places detections into equal time-of-day bins and samples strong detections from each bin while preferring different recordings. Candidates without a usable recording time are omitted.

### Review Order and Confirmation

After creating a queue, **Review order** controls traversal without changing queue membership:

* **Sampling order** preserves the order produced by the sampling strategy.
* **Highest score first** orders the sampled detections by score.
* **Chronological by recording** orders them by recording name and start time.

Some presence strategies can **skip remaining detections after confirmation**. When a detection is marked correct for the queued species, remaining pending detections for the same location, or the same location and date, are marked skipped. Turn off this option if every sampled detection should be reviewed. Skipping is reversible: changing the confirming review or disabling confirmation restores the applicable detections to pending.

## Reviewing Detections

The Review page displays a 10-second spectrogram around the detection. You can:

* Play the complete context or only the detected interval.
* Increase playback gain or apply high-pass and low-pass filters. These controls affect playback only.
* Drag on the spectrogram and click **Apply bounds** to revise the time and frequency bounds.
* Mark the identification Correct, Incorrect or Uncertain.
* Select a corrected species when the predicted species is wrong. You can enter a unique common or scientific name, species code, eBird code or BirdNET ID.
* Drag on the spectrogram and choose **Add detection** to save a separate manual annotation with its own species and time and frequency bounds. It appears under **All detections** without a model score. The original detection and its review stay unchanged.
* Add optional notes, then save and stop or save and advance to the next result.

Edits create a new detection revision. The original species and bounds remain available for reporting and export.

![Reviewing a detection on the spectrogram](images/GUI-ReviewPage.png)

## Reports and Exports

The Reports page summarizes analysis coverage, review queues and review progress by species. Validated reports include detections by species, presence by recording, presence by date and location, correctness by score range and first detections by species and date. Tables can be exported as CSV files.

**Export detections** creates a detailed CSV containing all detections or selected review states, optionally filtered by species or review queue.

Global reports include BirdNET IDs alongside public species codes. In global audio labels, the default is the eBird code when available and the BirdNET ID otherwise. Choose **BirdNET ID** for consistent global identifiers. Canadian projects use species codes by default. The **eBird code** option keeps the same species code for mammals, amphibians and Rooster.

**Export audio labels** creates one Audacity label file or Raven selection table per recording, or a CSV for all recordings. You can export current reviewed results or the original analysis results, choose default codes, alternate codes, common names or scientific names for labels, and control which review states are included. If recordings share a filename stem, exports use relative paths with file extensions to distinguish them. Existing label files are overwritten by default. Clear **Overwrite existing labels** to stop instead when a planned output file already exists.

![Analysis and review reports](images/GUI-ReportsPage.png)

![Choosing identifiers and review states for exported labels](images/GUI-LabelExportDialog.png)
