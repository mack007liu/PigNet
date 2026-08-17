"""Configurable anomaly rules with pluggable correction models."""

from abc import ABC, abstractmethod
from typing import List, Optional

from src.types import AnomalyResult, TemperatureReading


class AnomalyModel(ABC):
    """
    Abstract interface for body-temperature correction / scoring models.

    Replace RuleBasedAnomaly logic with a trained regressor by implementing this.
    """

    @abstractmethod
    def predict_corrected_temp(
        self,
        body_temp: float,
        ambient_temp: float,
    ) -> float:
        """Return corrected estimated core/body temperature."""

    @abstractmethod
    def anomaly_score(
        self,
        body_temp: float,
        ambient_temp: float,
    ) -> float:
        """Return anomaly score (higher = more suspicious)."""


class RuleBasedModel(AnomalyModel):
    """Simple rule-based placeholder using delta above ambient."""

    def __init__(self, baseline_delta: float = 10.0) -> None:
        self.baseline_delta = baseline_delta

    def predict_corrected_temp(self, body_temp: float, ambient_temp: float) -> float:
        # Placeholder: assume surface temp + fixed offset approximates body temp
        return body_temp + 2.0

    def anomaly_score(self, body_temp: float, ambient_temp: float) -> float:
        delta = body_temp - ambient_temp
        return max(0.0, delta - self.baseline_delta)


class AnomalyDetector:
    """
    Detect suspected fever / hyperthermia using configurable thresholds.

    Uses empirical rules by default; inject AnomalyModel for ML-based scoring.
    """

    def __init__(
        self,
        ambient_temp: float = 25.0,
        absolute_threshold: float = 40.0,
        delta_threshold: float = 12.0,
        model: Optional[AnomalyModel] = None,
    ) -> None:
        """
        Args:
            ambient_temp: Current barn ambient temperature (°C).
            absolute_threshold: Surface temp above this flags anomaly.
            delta_threshold: (body - ambient) above this flags anomaly.
            model: Optional correction/scoring model (replaces simple rules).
        """
        self.ambient_temp = ambient_temp
        self.absolute_threshold = absolute_threshold
        self.delta_threshold = delta_threshold
        self.model = model or RuleBasedModel(baseline_delta=delta_threshold)

    def check_single(
        self,
        reading: TemperatureReading,
        body_temp_key: str = "max_temp",
    ) -> AnomalyResult:
        """
        Assess one pig's temperature reading.

        Args:
            reading: TemperatureReading from thermal fusion.
            body_temp_key: Use 'max_temp', 'mean_temp', or a keypoint name.

        Returns:
            AnomalyResult with is_anomaly flag and score.
        """
        if body_temp_key == "max_temp":
            body_temp = reading.max_temp
        elif body_temp_key == "mean_temp":
            body_temp = reading.mean_temp
        elif body_temp_key in reading.keypoint_temps:
            body_temp = reading.keypoint_temps[body_temp_key]
        else:
            body_temp = reading.max_temp

        score = self.model.anomaly_score(body_temp, self.ambient_temp)
        corrected = self.model.predict_corrected_temp(body_temp, self.ambient_temp)

        is_anomaly = False
        reason = ""
        if body_temp >= self.absolute_threshold:
            is_anomaly = True
            reason = f"absolute:{body_temp:.1f}>={self.absolute_threshold:.1f}"
        elif (body_temp - self.ambient_temp) >= self.delta_threshold:
            is_anomaly = True
            reason = f"delta:{body_temp - self.ambient_temp:.1f}>={self.delta_threshold:.1f}"
        elif score > 0:
            is_anomaly = True
            reason = f"model_score:{score:.2f}"

        return AnomalyResult(
            track_id=reading.track_id,
            body_temp=corrected,
            ambient_temp=self.ambient_temp,
            is_anomaly=is_anomaly,
            score=score,
            reason=reason,
        )

    def check_batch(
        self,
        readings: List[TemperatureReading],
        body_temp_key: str = "max_temp",
    ) -> List[AnomalyResult]:
        """Assess multiple pigs; returns only entries where is_anomaly is True."""
        results = [self.check_single(r, body_temp_key) for r in readings]
        return [r for r in results if r.is_anomaly]
