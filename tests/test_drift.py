"""Testes unitários para cálculo de PSI e detecção de drift entre safras."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.monitoring.drift import classify_psi, compute_psi, evaluate_batch_drift


def test_classify_psi_thresholds() -> None:
    assert classify_psi(0.05) == "OK"
    assert classify_psi(0.15) == "WARN"
    assert classify_psi(0.30) == "ALERT"


def test_compute_psi_stable_vs_shifted_and_constant() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=1000)
    stable = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(2.0, 1.0, size=1000)

    assert compute_psi(ref, stable) < 0.10
    assert compute_psi(ref, shifted) > 0.25

    const_ref = np.full(100, 24.0)
    assert compute_psi(const_ref, np.full(50, 24.0)) == 0.0
    assert compute_psi(const_ref, np.full(50, 48.0)) > 0.25


def test_evaluate_batch_drift_reports_ok_and_alert() -> None:
    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame(
        {
            "prazo_horas": rng.choice([24, 96, 168], size=500),
            "hist_taxa_cancelamento": rng.uniform(0.0, 0.5, size=500),
        }
    )
    ok_df = pd.DataFrame(
        {
            "prazo_horas": rng.choice([24, 96, 168], size=500),
            "hist_taxa_cancelamento": rng.uniform(0.0, 0.5, size=500),
        }
    )
    drift_df = pd.DataFrame(
        {
            "prazo_horas": rng.choice([24, 96, 168], size=500),
            "hist_taxa_cancelamento": rng.uniform(0.4, 1.0, size=500),
        }
    )

    ok_report = evaluate_batch_drift(
        ref_df,
        ok_df,
        reference_probs=rng.uniform(0.1, 0.6, size=500),
        current_probs=rng.uniform(0.1, 0.6, size=500),
        features=["prazo_horas", "hist_taxa_cancelamento"],
    )
    assert ok_report["gate_status"] == "OK"

    alert_report = evaluate_batch_drift(
        ref_df,
        drift_df,
        reference_probs=rng.uniform(0.1, 0.4, size=500),
        current_probs=rng.uniform(0.5, 0.9, size=500),
        features=["prazo_horas", "hist_taxa_cancelamento"],
    )
    assert alert_report["gate_status"] == "ALERT"
    assert alert_report["score_drift"]["alert_rate_delta"] > 0.5
