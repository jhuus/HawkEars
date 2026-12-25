#!/usr/bin/env python3

from dataclasses import dataclass, field
from typing import Optional

from britekit.core.base_config import BaseConfig, InferenceConfig

"""
HawkEarsConfig is embedded in HawkEarsBaseConfig, which inherits from the
BriteKit BaseConfig class. That way you can do "cfg = HawkEarsBaseConfig()"
and then reference HawkEars-specific fields as cfg.hawkears.field, while
referencing BriteKit fields as cfg.audio.field, cfg.train.field, cfg.infer.field
or cfg.misc.field.
"""


BN_OVERLAPS = (0.0, 0.5, 1.0, 1.5)
DEFAULT_BN_OVERLAP = 1.0


@dataclass
class HawkEarsConfig:
    # Parameters related to location and date
    filelist: Optional[str] = (
        None  # CSV file with filename, latitude, longitude, recording_date
    )
    date: Optional[str] = None  # YYYY-MM-DD or "file" to extract from file names
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    region: Optional[str] = (
        None  # eBird county code or prefix, e.g. CA-ON=Ontario, CA-ON-OT=Ottawa
    )
    min_occurrence: float = (
        0.0002  # ignore species if occurrence less than this for location/week
    )

    # Override model-embedded display taxonomy, keyed by the model code.
    taxonomy_file: Optional[str] = "data/taxonomy.csv"

    # If specified, output labels for these classes only
    include_list: Optional[str] = None
    # If specified, exclude these classes from output
    exclude_list: Optional[str] = "data/exclude.txt"
    # Get occurrence info from this pickle file.
    occurrence_pickle: str = "data/occurrence.pkl"

    save_rarities: bool = False  # save labels for low-occurrence classes?
    heuristics_manager: Optional[str] = None
    model_mode: str = "hawkears"
    birdcode_checkpoint: str = "data/ckpt-birdcode"
    ensemble_weights_file: str = "data/ensemble-weights.json"
    birdcode_mapping_file: str = "data/birdcode-mapping.json"
    birdcode_batch_size: int = 1
    birdnet_checkpoint: str = "data/ckpt-birdnet"
    birdnet_mapping_file: str = "data/birdnet-mapping.json"
    birdnet_batch_size: int = 1
    birdnet_overlap_seconds: float = DEFAULT_BN_OVERLAP
    class_catalog: str = "data/classes.csv"

    # Regional calibration of mapped BirdCODE probabilities. Slope 1 and
    # intercept 0 provide identity calibration for older configurations.
    birdcode_platt_slope: float = 1.0
    birdcode_platt_intercept: float = 0.0
    birdcode_platt_epsilon: float = 1e-7

    # Regional calibration of mapped BirdNET probabilities.
    birdnet_platt_slope: float = 1.0
    birdnet_platt_intercept: float = 0.0
    birdnet_platt_epsilon: float = 1e-7

    # Optional calibration of the final HawkEars ensemble probabilities.
    hawkears_platt_slope: float = 1.0
    hawkears_platt_intercept: float = 0.0
    hawkears_platt_epsilon: float = 1e-7

    low_band_classifier: bool = True  # if true, include low-band classifier
    low_band_ckpt_folder: str = "data/ckpt-low-band"
    # Split variable-duration labels longer than this many seconds.
    max_label_length: Optional[float] = None
    # Omit variable-duration labels shorter than this many seconds.
    min_label_length: Optional[float] = None
    # Merge a trailing split fragment at or below this duration, distributing
    # it across the preceding pieces so no very short label is created.
    max_label_length_merge_threshold: float = 0.5


@dataclass
class HawkEarsInferenceConfig(InferenceConfig):
    staggered_hop_seconds: Optional[float] = 2.5


@dataclass
class HawkEarsBaseConfig(BaseConfig):
    infer: HawkEarsInferenceConfig = field(default_factory=HawkEarsInferenceConfig)
    hawkears: HawkEarsConfig = field(default_factory=HawkEarsConfig)
