#!/usr/bin/env python3

import logging
import math
from pathlib import Path
from typing import List, Mapping, Optional

import pandas as pd

from britekit import OccurrencePickleProvider

from hawkears.core.class_manager import ClassManager
from hawkears.core.config import HawkEarsBaseConfig
from hawkears.core.filelist import resolve_filelist_metadata
from hawkears.core.recording_date import extract_recording_date


class OccurrenceManager:
    def __init__(
        self,
        cfg: HawkEarsBaseConfig,
        class_mgr: ClassManager,
        recording_paths: Optional[List[str]] = None,
        date: Optional[str] = None,
        recording_metadata: Optional[Mapping[str, Mapping[str, object]]] = None,
        recording_root: Optional[Path] = None,
    ):
        self.cfg = cfg
        self.region = cfg.hawkears.region
        self.class_mgr = class_mgr
        self.recording_paths = recording_paths

        self.provider = OccurrencePickleProvider(cfg.hawkears.occurrence_pickle)
        self.class_name_set = self.provider.class_names
        self._region_has_data_cache: dict[str, bool] = {}
        self.logged_location_error = False
        self.file_info: Optional[dict[str, tuple[Optional[str], Optional[int]]]]

        if date is None:
            date = self.cfg.hawkears.date

        self.date = date
        if date is not None and date != "file":
            self.week_num = self._get_week_num_from_date_str(date)
        else:
            self.week_num = None

        if recording_metadata is not None:
            self._process_recording_metadata(recording_metadata)
        elif self.cfg.hawkears.filelist is None:
            if recording_paths is None:
                self.file_info = None
            else:
                self._process_recordings()
        elif recording_paths is not None and recording_root is not None:
            resolved = resolve_filelist_metadata(
                Path(self.cfg.hawkears.filelist),
                (Path(path) for path in recording_paths),
                recording_root,
            )
            self._process_recording_metadata(
                {str(path): metadata for path, metadata in resolved.items()}
            )
        else:
            self._process_file_list()

    @staticmethod
    def _recording_key(recording_path: str | Path) -> str:
        return str(Path(recording_path).expanduser().resolve())

    def _process_recording_metadata(
        self, recording_metadata: Mapping[str, Mapping[str, object]]
    ) -> None:
        """Use immutable per-recording location and date snapshots."""
        self.file_info = {}
        for recording_path, metadata in recording_metadata.items():
            recorded_at = metadata.get("recorded_at")
            week_num = (
                self._get_week_num_from_date_str(str(recorded_at)[:10])
                if recorded_at
                else self.week_num
            )
            region_value = metadata.get("region_code")
            region = str(region_value).strip() if region_value else None
            if region is None:
                latitude = metadata.get("latitude")
                longitude = metadata.get("longitude")
                if latitude is not None and longitude is not None:
                    county = self.provider.find_county(
                        float(str(latitude)), float(str(longitude))
                    )
                    region = county.code if county is not None else None
            self.file_info[self._recording_key(recording_path)] = (region, week_num)

    def has_recording(self, recording_path: str | Path) -> bool:
        """Return whether per-recording occurrence data includes this recording."""
        if self.file_info is None:
            return False
        return self._recording_key(recording_path) in self.file_info or (
            Path(recording_path).name in self.file_info
        )

    @staticmethod
    def _get_week_num_from_date_str(date_str):
        """Return week number in the range [0, 47] as used by eBird, i.e. 4 weeks per month"""
        if not isinstance(date_str, str):
            return None  # e.g. if filelist is used to filter recordings and no date is specified

        date_str = date_str.replace(
            "-", ""
        )  # for case with yyyy-mm-dd dates in CSV file
        if not date_str.isnumeric():
            return None

        if len(date_str) >= 4:
            month = int(date_str[-4:-2])
            day = int(date_str[-2:])
            if not 1 <= month <= 12 or not 1 <= day <= 31:
                return None
            week_num = (month - 1) * 4 + min(4, (day - 1) // 7 + 1)
            return week_num - 1
        else:
            return None

    def _get_week_num_from_filename(self, filename):
        date_str = extract_recording_date(filename)
        return self._get_week_num_from_date_str(date_str)

    def _process_file_list(self):
        """
        If a filelist was specified, create a dict mapping each filename
        to (eBird region/county code, week number).
        """
        df = pd.read_csv(
            self.cfg.hawkears.filelist,
            dtype={
                "filename": "string",
                "recording_date": "string",
                "region": "string",
            },
        )
        for key in ["filename", "recording_date"]:
            if key not in df:
                raise Exception(f"Missing {key} column in {self.cfg.hawkears.filelist}")

        if "region" not in df and ("latitude" not in df or "longitude" not in df):
            raise Exception(
                f"No locations are specified in {self.cfg.hawkears.filelist}"
            )

        self.file_info = {}
        for i, row in df.iterrows():
            filename = row["filename"]
            date = row["recording_date"]
            if date is not pd.NA and len(date) > 0:
                week_num = self._get_week_num_from_date_str(date)
                if week_num is None:
                    logging.warning(f"Warning invalid date string ignored ({date}).")
            else:
                week_num = self.week_num

            if "region" in row and row["region"] is not pd.NA:
                self.file_info[filename] = (row["region"], week_num)
            else:
                latitude = row["latitude"]
                longitude = row["longitude"]
                if math.isnan(latitude) or math.isnan(longitude):
                    if week_num is not None:
                        logging.warning(
                            f"{filename}: date will be ignored since no location specified."
                        )
                    self.file_info[filename] = (None, None)
                else:
                    county = self.provider.find_county(
                        row["latitude"], row["longitude"]
                    )
                    if county is None:
                        logging.warning(
                            f"{filename}: location/date processing will be skipped since no county matches {latitude=}, {longitude=}."
                        )
                        self.file_info[filename] = (None, None)
                    else:
                        self.file_info[filename] = (county.code, week_num)

    def _process_recordings(self):
        """
        If no filelist was specified, create a dict mapping each filename to (eBird region/county code, week number)
        using the global region or lat/lon and global or file-specific dates.
        """

        cfg = self.cfg.hawkears
        if cfg.region is not None:
            region = cfg.region
        else:
            county = self.provider.find_county(cfg.latitude, cfg.longitude)
            if county is None:
                raise ValueError(
                    f"No eBird county found for latitude={cfg.latitude}, longitude={cfg.longitude}."
                )

            region = county.code

        week_num = self.week_num
        self.file_info = {}
        for recording_path in self.recording_paths:
            name = Path(recording_path).name
            if self.date == "file":
                week_num = self._get_week_num_from_filename(name)
                if week_num is None:
                    logging.warning("No date in %s, using peak annual occurrence", name)

            self.file_info[name] = (region, week_num)

    def _location_and_week(self, recording_path):
        recording_key = self._recording_key(recording_path)
        filename = Path(recording_path).name
        if self.file_info is not None and recording_key in self.file_info:
            region, week_num = self.file_info[recording_key]
        elif self.file_info is not None and filename in self.file_info:
            region, week_num = self.file_info[filename]
        else:
            region = (
                self.region if hasattr(self, "region") else self.cfg.hawkears.region
            )
            week_num = self.week_num
            date = self.date if hasattr(self, "date") else self.cfg.hawkears.date
            if date == "file":
                week_num = self._get_week_num_from_filename(filename)
        return region, week_num

    def context(self, recording_path):
        """Return local data availability and week independently for each file."""
        region, week = self._location_and_week(recording_path)
        return bool(region and self._region_has_data(region)), week

    def get_value(self, recording_path: str | Path, class_name: str):
        assert (
            self.class_mgr.class_info_by_name(class_name) is not None
        ), f"Class {class_name} not found."

        if class_name not in self.class_name_set:
            # Unmodelled species have no basis for geographic exclusion.
            return 1.0

        region, week_num = self._location_and_week(recording_path)
        if region is None:
            # skip location/date filtering for this one,
            # e.g. a filelist entry with an invalid location
            return 1.0

        ret_val = self.provider.occurrence_value(
            class_name=class_name, region_code=region, week_num=week_num
        )
        location_found, class_found, occurrence = ret_val

        if not location_found:
            if not self.logged_location_error:
                logging.error(f"Error: location {region} not found")
                self.logged_location_error = True

            return 1.0

        assert region is not None
        if not self._region_has_data(region):
            # The location is valid, but no occurrence records exist for any
            # county it contains. Filtering would otherwise suppress every
            # modeled species.
            return 1.0

        if class_found:
            return occurrence
        else:
            return 0.0

    def _region_has_data(self, region_code: str) -> bool:
        """Return whether any county in a known region has occurrence records."""

        if region_code in self._region_has_data_cache:
            return self._region_has_data_cache[region_code]

        counties = self.provider.find_counties(region_code)
        if self.provider.format_version == 1:
            occurrences = self.provider.data["occurrences"]
            has_data = any(bool(occurrences.get(county.code)) for county in counties)
        else:
            has_data = any(
                self.provider.area_offsets[county.index]
                < self.provider.area_offsets[county.index + 1]
                for county in counties
            )

        self._region_has_data_cache[region_code] = has_data
        return has_data
