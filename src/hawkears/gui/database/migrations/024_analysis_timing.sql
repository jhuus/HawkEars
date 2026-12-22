-- Totals for measured attempts, excluding time between cancellation and resume.
ALTER TABLE analysis_run ADD COLUMN initialization_seconds REAL NOT NULL DEFAULT 0;
ALTER TABLE analysis_run ADD COLUMN inference_seconds REAL NOT NULL DEFAULT 0;
ALTER TABLE analysis_run ADD COLUMN audio_seconds REAL NOT NULL DEFAULT 0;
ALTER TABLE analysis_run ADD COLUMN timed_recordings INTEGER NOT NULL DEFAULT 0;
