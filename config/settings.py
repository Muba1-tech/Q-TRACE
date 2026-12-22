"""Application-wide settings, resource bounds, and scientific theme constants."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_OUTPUT_DIR = PROJECT_ROOT / "reports" / "output"
BENCHMARK_RESULTS_DIR = PROJECT_ROOT / "experiments" / "benchmark_results"
LOGS_DIR = PROJECT_ROOT / "logs"


@dataclass(frozen=True)
class ThemePalette:
    background: str = "#0b0f17"
    surface: str = "#111827"
    surface_alt: str = "#182234"
    border: str = "#24324a"
    text_primary: str = "#e5edf7"
    text_muted: str = "#94a3b8"
    accent_cyan: str = "#00d4ff"
    accent_blue: str = "#3b82f6"
    success: str = "#10b981"
    warning: str = "#f59e0b"
    danger: str = "#ef4444"
    purple: str = "#8b5cf6"


@dataclass
class Settings:
    """Centralized configuration and safety limits for Q-TRACE."""

    app_name: str = "Q-TRACE"
    full_title: str = (
        "Counterfactual Causal Intelligence Framework for Autonomous Quantum "
        "Circuit Failure Diagnosis, Adaptive Optimization and Resilience Verification"
    )
    tagline: str = "Never Trust a Quantum Result. Diagnose. Intervene. Verify."
    version: str = "1.0.0"

    # Security and simulation resource limits
    max_qubits: int = 10
    max_equivalence_qubits: int = 8
    max_gates: int = 500
    min_shots: int = 100
    max_shots: int = 20000
    default_shots: int = 2048
    simulation_timeout_seconds: float = 30.0
    default_seed: int = 42

    # Verification and statistical tolerances
    equivalence_tolerance: float = 1e-8
    significance_alpha: float = 0.05
    min_improvement_tv_reduction: float = 0.015
    default_replication_seeds: int = 5

    # Database and output paths
    db_path: Path = field(default_factory=lambda: DATA_DIR / "qtrace.db")
    reports_dir: Path = field(default_factory=lambda: REPORTS_OUTPUT_DIR)
    benchmark_dir: Path = field(default_factory=lambda: BENCHMARK_RESULTS_DIR)
    logs_dir: Path = field(default_factory=lambda: LOGS_DIR)

    theme: ThemePalette = field(default_factory=ThemePalette)

    def ensure_directories(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def database_url(self) -> str:
        env_url = os.environ.get("QTRACE_DATABASE_URL", "").strip()
        if env_url:
            return env_url
        return f"sqlite:///{self.db_path.as_posix()}"


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
        _SETTINGS.ensure_directories()
        configure_logging(_SETTINGS.logs_dir)
    return _SETTINGS


def configure_logging(logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("qtrace")
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    file_handler = logging.FileHandler(logs_dir / "qtrace.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(stream_handler)
    root.addHandler(file_handler)
