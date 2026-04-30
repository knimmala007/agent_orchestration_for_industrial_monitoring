# =============================================================================
# agents/predictive_maintenance.py
# PHASE 3 — Predictive Maintenance Agent (Replit inference side)
# Platform: Replit Pro (Python 3.11, no PyTorch)
#
# Loads trained models from Colab:
#   - iso_forest.pkl
#   - scaler.pkl
#   - anomaly_detector.onnx
#   - recon_stats.json
#
# Implements two-stage anomaly detection:
#   Stage 1: Isolation Forest scoring (fast gate)
#   Stage 2: CNN Autoencoder reconstruction error (if suspicious)
#
# Outputs:
#   - anomaly_score (IsoForest)
#   - reconstruction_error (CNN)
#   - severity (NORMAL / WATCH / WARNING / CRITICAL)
#   - rul_hours (remaining useful life estimate)
# =============================================================================

import os
import json
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
import numpy as np
import joblib
import onnxruntime as ort
from sklearn.preprocessing import StandardScaler

# Configure logging
logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTS — PRD Section 5.4 (locked, never change)
# =============================================================================

FEATURE_COLS = [
    "motor_rpm",
    "motor_current_a",
    "process_temp_c",
    "process_pressure_bar",
    "flow_rate_lpm",
    "equipment_kwh",
]
N_FEATURES = 6
SEQ_LEN = 60

# IsoForest severity thresholds — from PRD Section 7.3
ISO_SEVERITY_THRESHOLDS = {
    "CRITICAL": (-1.00, -0.40),
    "HIGH": (-0.40, -0.20),
    "MEDIUM": (-0.20, -0.10),
    "LOW": (-0.10, -0.05),
    "NORMAL": (-0.05, 1.00),
}

# CNN severity thresholds — loaded from recon_stats.json at init
CNN_SEVERITY_THRESHOLDS = {}  # populated at runtime

# RUL estimation params
MIN_ERROR_BUFFER = 20  # need 20 errors before estimating RUL
RUL_TREND_WINDOW = 720  # fit trend on last 720 data points
RUL_THRESHOLD_MULTIPLIER = 3.0  # when error crosses 3× threshold, component fails

# =============================================================================
# MODEL FILE PATHS
# =============================================================================

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
ISO_PATH = os.path.join(MODEL_DIR, "iso_forest.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ONNX_PATH = os.path.join(MODEL_DIR, "anomaly_detector.onnx")
STATS_PATH = os.path.join(MODEL_DIR, "recon_stats.json")

# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class AnomalyDetectionResult:
    """Output from predictive maintenance agent."""

    timestamp: str
    isolation_forest_score: float  # -1 to 1
    severity_iso: str  # NORMAL / LOW / MEDIUM / HIGH / CRITICAL
    reconstruction_error: Optional[float]  # None if not computed
    severity_cnn: Optional[str]  # None if not computed
    final_severity: str  # max(severity_iso, severity_cnn)
    rul_hours: Optional[float]  # None if not enough history
    affected_equipment: str  # which sensor triggered alert
    confidence_score: float  # 0-1
    is_alert: bool  # True if WATCH or higher
    metadata: Dict[str, Any]  # diagnostic info


# =============================================================================
# SLIDING WINDOW BUFFER (for CNN input)
# =============================================================================


class SlidingWindowBuffer:
    """
    Maintains a rolling 60-step buffer of scaled sensor values.
    Used to feed 60-timestep windows to CNN Autoencoder.
    """

    def __init__(self, n_features: int = 6, seq_len: int = 60):
        self.seq_len = seq_len
        self.n_features = n_features
        self.buffer = np.zeros((seq_len, n_features), dtype=np.float32)
        self.is_full = False

    def push(self, scaled_row: np.ndarray):
        """Add a new scaled sensor row, shift buffer left."""
        # Shift all rows left, append new row at end
        self.buffer = np.vstack([self.buffer[1:], scaled_row.reshape(1, -1)])
        if not self.is_full and np.sum(self.buffer) != 0:
            self.is_full = True

    def get_window(self) -> np.ndarray:
        """Return current buffer as (1, seq_len, n_features) for ONNX."""
        return self.buffer.reshape(1, self.seq_len, self.n_features).astype(np.float32)

    def reset(self):
        """Clear buffer (e.g., on equipment restart)."""
        self.buffer = np.zeros((self.seq_len, self.n_features), dtype=np.float32)
        self.is_full = False


# =============================================================================
# ERROR HISTORY TRACKING (for RUL estimation)
# =============================================================================


class ReconstructionErrorHistory:
    """
    Maintains rolling history of CNN reconstruction errors.
    Used to fit degradation trends and estimate RUL.
    """

    def __init__(self, max_history: int = 1440):
        self.max_history = max_history
        self.errors = []
        self.timestamps = []

    def push(self, timestamp: str, error: float):
        """Add error and timestamp to history."""
        self.errors.append(error)
        self.timestamps.append(timestamp)
        # Keep only recent history
        if len(self.errors) > self.max_history:
            self.errors.pop(0)
            self.timestamps.pop(0)

    def get_trend(self, window: int = 720) -> Optional[tuple]:
        """
        Fit linear trend to last `window` errors.
        Returns (slope, intercept) or None if not enough data.
        """
        if len(self.errors) < window:
            return None
        recent_errors = np.array(self.errors[-window:])
        x = np.arange(len(recent_errors))
        # Linear regression: fit line to (x, error)
        slope, intercept = np.polyfit(x, recent_errors, 1)
        return slope, intercept

    def reset(self):
        """Clear history."""
        self.errors = []
        self.timestamps = []


# =============================================================================
# MAINTENANCE AGENT CLASS
# =============================================================================


class PredictiveMaintenanceAgent:
    """
    Two-stage anomaly detection pipeline:
      Stage 1: Isolation Forest (fast, binary: anomaly or normal)
      Stage 2: CNN Autoencoder (detailed, reconstruction error on suspicious cases)
    """

    def __init__(self):
        """Load all trained models and initialize buffers."""
        self._validate_model_files()
        self._load_models()
        self._load_thresholds()
        self._init_buffers()

    def _validate_model_files(self):
        """Verify all 4 required model files exist."""
        required = [ISO_PATH, SCALER_PATH, ONNX_PATH, STATS_PATH]
        missing = [p for p in required if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                f"Missing model files:\n  " + "\n  ".join(missing) + "\n"
                "Run 'git pull origin main' on Replit to download from GitHub"
            )
        logger.info(f"✅ All model files found in {MODEL_DIR}")

    def _load_models(self):
        """Load scaler, Isolation Forest, and ONNX session."""
        # StandardScaler
        self.scaler = joblib.load(SCALER_PATH)
        logger.info(f"✅ Loaded scaler from {SCALER_PATH}")

        # Isolation Forest
        self.iso_model = joblib.load(ISO_PATH)
        logger.info(f"✅ Loaded Isolation Forest from {ISO_PATH}")

        # ONNX session (singleton — loaded once at startup)
        self.ort_session = ort.InferenceSession(ONNX_PATH)
        logger.info(f"✅ Loaded ONNX model from {ONNX_PATH}")

    def _load_thresholds(self):
        """Load reconstruction error thresholds from recon_stats.json."""
        global CNN_SEVERITY_THRESHOLDS
        with open(STATS_PATH, "r") as f:
            stats = json.load(f)
        CNN_SEVERITY_THRESHOLDS = {
            "recon_mean": stats["recon_mean"],
            "recon_std": stats["recon_std"],
            "NORMAL": (0, stats["threshold_watch"]),
            "WATCH": (stats["threshold_watch"], stats["threshold_warning"]),
            "WARNING": (stats["threshold_warning"], stats["threshold_critical"]),
            "CRITICAL": (stats["threshold_critical"], float("inf")),
        }
        logger.info(
            f"✅ Loaded thresholds: "
            f"WATCH={CNN_SEVERITY_THRESHOLDS['WATCH'][0]:.6f}, "
            f"WARNING={CNN_SEVERITY_THRESHOLDS['WARNING'][0]:.6f}, "
            f"CRITICAL={CNN_SEVERITY_THRESHOLDS['CRITICAL'][0]:.6f}"
        )

    def _init_buffers(self):
        """Initialize sliding window and error history."""
        self.window_buffer = SlidingWindowBuffer(N_FEATURES, SEQ_LEN)
        self.error_history = ReconstructionErrorHistory()
        logger.info("✅ Initialized sliding window and error history buffers")

    def _extract_features(self, sensor_data: Dict[str, float]) -> np.ndarray:
        """Extract the 6 locked features in correct order."""
        try:
            raw = np.array([sensor_data[col] for col in FEATURE_COLS], dtype=np.float32)
            return raw
        except KeyError as e:
            raise ValueError(f"Missing feature column: {e}")

    def _stage1_isolation_forest(self, scaled_row: np.ndarray) -> tuple:
        """
        Stage 1: Isolation Forest scoring.
        Returns (anomaly_score, severity_label, is_suspicious).
        """
        # IsoForest score_samples: -1 (anomaly) to +1 (normal)
        score = float(self.iso_model.score_samples(scaled_row.reshape(1, -1))[0])

        # Map score to severity
        severity = "NORMAL"
        for sev, (lo, hi) in ISO_SEVERITY_THRESHOLDS.items():
            if lo <= score < hi:
                severity = sev
                break

        # Suspicious if score < -0.10 (Stage 2 gate)
        is_suspicious = score < -0.10

        return score, severity, is_suspicious

    def _stage2_cnn_autoencoder(self, scaled_row: np.ndarray) -> tuple:
        """
        Stage 2: CNN Autoencoder reconstruction error.
        Returns (reconstruction_error, severity_label).
        Runs ONLY if Stage 1 flagged as suspicious.
        """
        # Add to rolling window
        self.window_buffer.push(scaled_row)

        # If buffer not yet full, can't compute
        if not self.window_buffer.is_full:
            return None, None

        # Get 60-step window and run ONNX inference
        window = self.window_buffer.get_window()
        recon = self.ort_session.run(None, {"input": window})[0]

        # Compute per-window MSE
        recon_error = float(np.mean((window - recon) ** 2))

        # Map error to severity
        severity = "NORMAL"
        for sev in ["CRITICAL", "WARNING", "WATCH", "NORMAL"]:
            lo, hi = CNN_SEVERITY_THRESHOLDS[sev]
            if lo <= recon_error < hi:
                severity = sev
                break

        return recon_error, severity

    def _estimate_rul(self, recon_error: float, final_severity: str) -> Optional[float]:
        """
        Estimate remaining useful life (RUL) in hours.
        Fits trend to recent reconstruction errors and extrapolates to failure.
        """
        if final_severity not in ["WATCH", "WARNING", "CRITICAL"]:
            return None  # No degradation signal

        if len(self.error_history.errors) < MIN_ERROR_BUFFER:
            return None  # Not enough history yet

        trend = self.error_history.get_trend(RUL_TREND_WINDOW)
        if trend is None:
            return None

        slope, intercept = trend

        if slope <= 0:
            # Not degrading, or data too flat
            return None

        # Extrapolate to failure: when error crosses 3σ threshold
        threshold = (
            CNN_SEVERITY_THRESHOLDS["recon_mean"]
            + RUL_THRESHOLD_MULTIPLIER * CNN_SEVERITY_THRESHOLDS["recon_std"]
        )

        # Solve: intercept + slope*t = threshold  →  t = (threshold - intercept) / slope
        rul_steps = (threshold - intercept) / slope

        # Convert steps to hours (assuming 1 step = 1 minute)
        rul_hours = rul_steps / 60.0

        return max(0, rul_hours)  # Never negative

    async def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main inference pipeline.
        Called once per cycle from orchestrator/graph.py
        """
        timestamp = state.get("timestamp", "unknown")
        sensor_data = state.get("sensor_snapshot", {})

        try:
            # Extract and scale features
            raw_features = self._extract_features(sensor_data)
            scaled_features = self.scaler.transform(raw_features.reshape(1, -1))[0]

            # STAGE 1 — Isolation Forest
            iso_score, sev_iso, is_suspicious = self._stage1_isolation_forest(
                scaled_features
            )

            # STAGE 2 — CNN Autoencoder (only if suspicious)
            recon_error = None
            sev_cnn = None
            if is_suspicious:
                recon_error, sev_cnn = self._stage2_cnn_autoencoder(scaled_features)

            # Determine final severity
            if sev_cnn:
                final_severity = max(
                    [sev_iso, sev_cnn],
                    key=lambda s: ["NORMAL", "LOW", "MEDIUM", "HIGH", "CRITICAL"].index(
                        s
                    ),
                )
            else:
                final_severity = sev_iso

            # Store error in history (for RUL trending)
            if recon_error is not None:
                self.error_history.push(timestamp, recon_error)

            # Estimate RUL
            rul = self._estimate_rul(recon_error, final_severity)

            # Identify affected equipment
            if is_suspicious:
                # Find which feature deviated most
                feature_zscores = np.abs(
                    (scaled_features - self.scaler.mean_) / self.scaler.scale_
                )
                affected_idx = np.argmax(feature_zscores)
                affected_equipment = FEATURE_COLS[affected_idx]
            else:
                affected_equipment = "none"

            # Confidence score (0-1)
            # Higher |iso_score| → more confident in anomaly
            confidence = min(1.0, abs(iso_score))

            # Alert flag
            is_alert = final_severity in ["WATCH", "WARNING", "CRITICAL"]

            result = AnomalyDetectionResult(
                timestamp=timestamp,
                isolation_forest_score=iso_score,
                severity_iso=sev_iso,
                reconstruction_error=recon_error,
                severity_cnn=sev_cnn,
                final_severity=final_severity,
                rul_hours=rul,
                affected_equipment=affected_equipment,
                confidence_score=confidence,
                is_alert=is_alert,
                metadata={
                    "num_errors_in_history": len(self.error_history.errors),
                    "has_rul_estimate": rul is not None,
                    "is_window_full": self.window_buffer.is_full,
                },
            )

            logger.debug(f"Anomaly detection: {final_severity} on {affected_equipment}")

            return {
                "timestamp": timestamp,
                "anomaly_score": iso_score,
                "severity": final_severity,
                "reconstruction_error": recon_error,
                "rul_hours": rul,
                "affected_equipment": affected_equipment,
                "is_alert": is_alert,
                "confidence": confidence,
            }

        except Exception as e:
            logger.error(f"Maintenance agent error: {e}")
            return {
                "timestamp": timestamp,
                "anomaly_score": None,
                "severity": "ERROR",
                "reconstruction_error": None,
                "rul_hours": None,
                "affected_equipment": "unknown",
                "is_alert": False,
                "confidence": 0.0,
                "error": str(e),
            }


# Singleton instance — load once at import
_agent_instance = None


def get_agent() -> PredictiveMaintenanceAgent:
    """Get or create singleton agent instance."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = PredictiveMaintenanceAgent()
    return _agent_instance


# For direct testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agent = get_agent()
    print("✅ Maintenance agent loaded successfully")
