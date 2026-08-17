"""Tests for end-to-end PigMonitorPipeline."""

from src.pipeline.monitor import PigMonitorPipeline
from src.types import PipelineResult


def test_pipeline_run_mock(rgb_frame, thermal_frame, identity_homography) -> None:
    pipeline = PigMonitorPipeline(mock=True, homography_matrix=identity_homography)
    results = pipeline.run(rgb_frame, thermal_frame)
    assert len(results) >= 1
    r = results[0]
    assert isinstance(r, PipelineResult)
    assert r.track_id > 0
    assert r.temperature.max_temp > 0
    assert isinstance(r.is_anomaly, bool)


def test_pipeline_step_methods(rgb_frame, thermal_frame, identity_homography) -> None:
    pipeline = PigMonitorPipeline(mock=True, homography_matrix=identity_homography)

    dets = pipeline.detect_pigs(rgb_frame)
    assert len(dets) >= 1

    tracks = pipeline.track_pigs(dets)
    assert len(tracks) >= 1

    temps = pipeline.extract_temperature(tracks, thermal_frame, identity_homography)
    assert len(temps) == len(tracks)

    anomalies = pipeline.check_anomaly(temps)
    assert isinstance(anomalies, list)


def test_pipeline_anomaly_flag_on_hot_frame(rgb_frame, thermal_frame, identity_homography) -> None:
    pipeline = PigMonitorPipeline(
        mock=True,
        homography_matrix=identity_homography,
    )
    # Lower thresholds to trigger anomaly on hot synthetic patch
    from src.anomaly.detector import AnomalyDetector

    pipeline.anomaly_detector = AnomalyDetector(
        ambient_temp=25.0,
        absolute_threshold=38.0,
        delta_threshold=8.0,
    )
    results = pipeline.run(rgb_frame, thermal_frame)
    assert any(r.is_anomaly for r in results)


def test_pipeline_reset_tracker(rgb_frame, thermal_frame) -> None:
    pipeline = PigMonitorPipeline(mock=True)
    pipeline.run(rgb_frame, thermal_frame)
    pipeline.reset_tracker()
    results = pipeline.run(rgb_frame, thermal_frame)
    assert results[0].track_id == 1
