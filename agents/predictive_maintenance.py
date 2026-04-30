# =============================================================================
# agents/predictive_maintenance.py
# PLATFORM: REPLIT PRO — Phase 3 Inference (NO PyTorch)
# 
# Loads 3 trained artifacts from Colab via GitHub:
#   - iso_forest.pkl       (Isolation Forest, 200 estimators)
#   - scaler.pkl           (StandardScaler fit on normal rows)
#   - anomaly_detector.onnx (CNN Autoencoder, opset 17)
#   - recon_stats.json     (σ thresholds for severity mapping)
#
# Implements two-stage pipeline per PRD Section 7.3:
#   Stage 1: IsoForest scoring on 6-feature snapshot
#   Stage 2: CNN Autoencoder reconstruction error (if suspicious)
#   Severity: 4-level mapping (NORMAL/WATCH/WARNING/CRITICAL)
#   RUL: Linear degradation trend extrapolation
# =============================================================================

import os
import json
import joblib
import numpy as np
import onnxruntime as ort
from typing import Dict, Optional, List
from collections import deque
from datetime import datetime


class PredictiveMaintenanceAgent:
    """
    PRD Section 7.3 — Predictive Maintenance Agent
    
    Detects equipment degradation via anomaly scoring and reconstruction error.
    Maintains a 60-step sliding buffer for CNN autoencoder inference.
    Computes RUL via linear degradation trend.
    """

    def __init__(self, models_dir: str = "models"):
        """
        Initialize agent — load all trained artifacts.
        
        Args:
            models_dir: Path to directory containing iso_forest.pkl, scaler.pkl,
                       anomaly_detector.onnx, recon_stats.json
        """
        self.models_dir = models_dir
        self.feature_cols = [
            "motor_rpm",
            "motor_current_a",
            "process_temp_c",
            "process_pressure_bar",
            "flow_rate_lpm",
            "equipment_kwh",
        ]
        self.n_features = len(self.feature_cols)
        self.seq_len = 60

        # Load artifacts
        self._load_models()
        self._load_thresholds()

        # Rolling buffer for CNN sliding window (60 steps)
        self.recon_error_buffer = deque(maxlen=self.seq_len)
        
        # Statistics for RUL estimation
        self.error_history = deque(maxlen=720)  # 12 hours at 1-min resolution

    def _load_models(self):
        """Load all trained model artifacts from disk."""
        iso_path    = os.path.join(self.models_dir, "iso_forest.pkl")
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        onnx_path   = os.path.join(self.models_dir, "anomaly_detector.onnx")

        # Verify files exist
        for path, name in [
            (iso_path, "iso_forest.pkl"),
            (scaler_path, "scaler.pkl"),
            (onnx_path, "anomaly_detector.onnx"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"❌ {name} not found at {path}\n"
                    f"   Fix: On Replit → git pull origin main"
                )

        # Load with joblib (scikit-learn models)
        self.iso_model = joblib.load(iso_path)
        self.scaler = joblib.load(scaler_path)

        # Load ONNX with onnxruntime (CNN Autoencoder)
        self.onnx_session = ort.InferenceSession(onnx_path)

        print(f"✅ Models loaded:")
        print(f"   iso_forest.pkl        ({os.path.getsize(iso_path)/1024:.0f} KB)")
        print(f"   scaler.pkl            ({os.path.getsize(scaler_path)/1024:.0f} KB)")
        print(f"   anomaly_detector.onnx ({os.path.getsize(onnx_path)/1024:.0f} KB)")

    def _load_thresholds(self):
        """Load reconstruction error thresholds from recon_stats.json."""
        stats_path = os.path.join(self.models_dir, "recon_stats.json")

        if not os.path.exists(stats_path):
            raise FileNotFoundError(
                f"❌ recon_stats.json not found at {stats_path}\n"
                f"   Fix: On Colab Cell 11 → Cell 16 git push"
            )

        with open(stats_path, "r") as f:
            self.recon_stats = json.load(f)

        self.threshold_watch    = self.recon_stats["threshold_watch"]
        self.threshold_warning  = self.recon_stats["threshold_warning"]
        self.threshold_critical = self.recon_stats["threshold_critical"]

        print(f"✅ Thresholds loaded:")
        print(f"   WATCH    : > {self.threshold_watch:.6f}")
        print(f"   WARNING  : > {self.threshold_warning:.6f}")
        print(f"   CRITICAL : > {self.threshold_critical:.6f}")

    async def run(self, state: Dict) -> Dict:
        """
        Main pipeline — called once per sensor snapshot.
        
        Args:
            state: IndustrialState dict with sensor_data field
        
        Returns:
            Dict with keys:
                - iso_score: IsoForest anomaly score (-1 to 1)
                - iso_prediction: -1=anomaly, +1=normal
                - cnn_error: reconstruction error (if stage 2 runs)
                - severity: NORMAL/WATCH/WARNING/CRITICAL
                - affected_equipment: list of flagged channels
                - rul_hours: estimated remaining useful life
                - recommendation: action string
        """
        sensor_data = state.get("sensor_data", {})
        
        # ── STAGE 1: Isolation Forest scoring ────────────────────────────────
        raw_features = np.array([
            sensor_data.get(col, 0.0) for col in self.feature_cols
        ]).reshape(1, -1)

        scaled_features = self.scaler.transform(raw_features)
        iso_score = float(self.iso_model.score_samples(scaled_features)[0])
        iso_pred  = int(self.iso_model.predict(scaled_features)[0])

        severity = "NORMAL"
        cnn_error = None
        affected_equipment = []

        # ── STAGE 2: CNN Autoencoder (triggered if IsoForest suspicious) ─────
        # Threshold -0.10 for IsoForest score per PRD Section 7.3
        if iso_score < -0.10:
            cnn_error, severity, affected_equipment = self._run_cnn_pipeline(
                scaled_features
            )

        # ── RUL Estimation ───────────────────────────────────────────────────
        rul_hours = self._estimate_rul(severity)

        # ── Build recommendation ─────────────────────────────────────────────
        recommendation = self._build_recommendation(severity, affected_equipment)

        result = {
            "iso_score": iso_score,
            "iso_prediction": iso_pred,
            "cnn_error": cnn_error,
            "severity": severity,
            "affected_equipment": affected_equipment,
            "rul_hours": rul_hours,
            "recommendation": recommendation,
            "timestamp": datetime.utcnow().isoformat(),
        }

        return result

    def _run_cnn_pipeline(self, scaled_snapshot: np.ndarray) -> tuple:
        """
        Stage 2: CNN Autoencoder anomaly detection.
        
        Maintains 60-step sliding window. Computes reconstruction error.
        Maps error to severity level via σ thresholds.
        
        Args:
            scaled_snapshot: (1, 6) scaled feature array
        
        Returns:
            (cnn_error, severity_str, affected_equipment_list)
        """
        # Add snapshot to rolling buffer
        self.recon_error_buffer.append(scaled_snapshot[0])

        # Need at least 60 steps in buffer before inference
        if len(self.recon_error_buffer) < self.seq_len:
            return None, "NORMAL", []

        # Build window: (1, 60, 6)
        window = np.array(list(self.recon_error_buffer), dtype=np.float32)
        window = window.reshape(1, self.seq_len, self.n_features)

        # ONNX inference
        recon = self.onnx_session.run(None, {"input": window})[0]
        cnn_error = float(np.mean((window - recon) ** 2))

        # Store error for RUL estimation
        self.error_history.append(cnn_error)

        # Map error to severity via σ thresholds
        if cnn_error > self.threshold_critical:
            severity = "CRITICAL"
        elif cnn_error > self.threshold_warning:
            severity = "WARNING"
        elif cnn_error > self.threshold_watch:
            severity = "WATCH"
        else:
            severity = "NORMAL"

        # Identify affected equipment (all 6 are monitored)
        affected = (
            self.feature_cols if severity != "NORMAL" else []
        )

        return cnn_error, severity, affected

    def _estimate_rul(self, severity: str) -> Optional[float]:
        """
        Estimate Remaining Useful Life via linear regression.
        
        Fits a line to the last 720 errors (12 hours).
        Extrapolates time to threshold crossing.
        
        Args:
            severity: Current severity level
        
        Returns:
            RUL in hours (float), or None if not enough data
        """
        if severity == "NORMAL" or len(self.error_history) < 20:
            return None

        errors = np.array(list(self.error_history))
        x = np.arange(len(errors)).reshape(-1, 1)
        y = errors

        # Simple linear regression: y = mx + b
        A = np.vstack([x.flatten(), np.ones(len(x))]).T
        try:
            m, b = np.linalg.lstsq(A, y, rcond=None)[0]
        except:
            return None

        if m <= 0:
            # Not degrading, return None
            return None

        # Extrapolate to threshold
        threshold = self.threshold_critical
        time_to_threshold = (threshold - b) / m

        # Convert from minutes to hours (data is 1-min resolution)
        rul_hours = float(time_to_threshold / 60.0)

        # Return only if positive
        return max(rul_hours, 0) if rul_hours > 0 else None

    def _build_recommendation(self, severity: str,
                              affected_equipment: List[str]) -> str:
        """Build human-readable action recommendation."""
        if severity == "CRITICAL":
            return (
                f"🔴 CRITICAL: Schedule immediate maintenance. "
                f"Equipment: {', '.join(affected_equipment)}"
            )
        elif severity == "WARNING":
            return (
                f"🟠 WARNING: Schedule maintenance within 24h. "
                f"Equipment: {', '.join(affected_equipment)}"
            )
        elif severity == "WATCH":
            return (
                f"🟡 WATCH: Monitor closely. "
                f"Equipment: {', '.join(affected_equipment)}"
            )
        else:
            return "🟢 NORMAL: No action required"


# ── Standalone smoke test ────────────────────────────────────────────────────
if __name__ == "__main__":
    # Quick validation that agent can initialize
    try:
        agent = PredictiveMaintenanceAgent()
        print("\n✅ Agent initialized successfully")
        print("   Ready for inference")
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        exit(1)
