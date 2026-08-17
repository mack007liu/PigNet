"""Tests for anomaly detection module."""

from src.anomaly.detector import AnomalyDetector, RuleBasedModel
from src.types import TemperatureReading


def test_normal_temperature_not_anomaly() -> None:
    detector = AnomalyDetector(ambient_temp=25.0, absolute_threshold=40.0, delta_threshold=12.0)
    reading = TemperatureReading(track_id=1, mean_temp=32.0, max_temp=33.0)
    result = detector.check_single(reading)
    assert result.is_anomaly is False


def test_high_absolute_temp_anomaly() -> None:
    detector = AnomalyDetector(ambient_temp=25.0, absolute_threshold=40.0, delta_threshold=12.0)
    reading = TemperatureReading(track_id=2, mean_temp=38.0, max_temp=41.5)
    result = detector.check_single(reading)
    assert result.is_anomaly is True
    assert "absolute" in result.reason


def test_high_delta_anomaly() -> None:
    detector = AnomalyDetector(ambient_temp=20.0, absolute_threshold=45.0, delta_threshold=10.0)
    reading = TemperatureReading(track_id=3, mean_temp=30.0, max_temp=35.0)
    result = detector.check_single(reading)
    assert result.is_anomaly is True


def test_check_batch_returns_only_anomalies() -> None:
    detector = AnomalyDetector(ambient_temp=25.0, absolute_threshold=40.0, delta_threshold=12.0)
    readings = [
        TemperatureReading(track_id=1, mean_temp=32.0, max_temp=33.0),
        TemperatureReading(track_id=2, mean_temp=38.0, max_temp=42.0),
    ]
    anomalies = detector.check_batch(readings)
    assert len(anomalies) == 1
    assert anomalies[0].track_id == 2


def test_rule_based_model_interface() -> None:
    model = RuleBasedModel(baseline_delta=10.0)
    score = model.anomaly_score(36.0, 25.0)
    assert score == 1.0
