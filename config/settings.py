"""Central configuration for the Landslide Investigation AI system.

All tunable values are read from environment variables (optionally from a .env
file) so that no API key or deployment-specific value is ever hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv absent is not fatal
    pass


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATASETS_DIR = ROOT_DIR / "datasets"
OUTPUTS_DIR = ROOT_DIR / "outputs"
ASSETS_DIR = ROOT_DIR / "assets"

SAMPLE_REPORTS_DIR = DATASETS_DIR / "sample_witness_reports"
SAMPLE_IMAGES_DIR = DATASETS_DIR / "sample_landslide_images"
SAMPLE_RAINFALL_DIR = DATASETS_DIR / "sample_rainfall_data"

for _d in (MODELS_DIR, OUTPUTS_DIR, SAMPLE_REPORTS_DIR, SAMPLE_IMAGES_DIR, SAMPLE_RAINFALL_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    """Runtime configuration. Instantiate once via :func:`get_settings`."""

    # ---------------- LLM / embedding provider ---------------- #
    # Any OpenAI-compatible endpoint works (OpenAI, Azure, Groq, Ollama,
    # OpenRouter, vLLM, ...). Leave the key unset to run in Local Mode.
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini").strip())
    vision_model: str = field(default_factory=lambda: os.getenv("VISION_MODEL", "gpt-4o-mini").strip())
    judge_model: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", "gpt-4o-mini").strip())
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
    )

    # Temperatures follow the research paper (Section 3.1.2 / 3.1.3 / 3.2.2).
    summary_temperature: float = field(default_factory=lambda: _env_float("SUMMARY_TEMPERATURE", 0.1))
    judge_temperature: float = field(default_factory=lambda: _env_float("JUDGE_TEMPERATURE", 0.0))
    ensemble_temperature: float = field(default_factory=lambda: _env_float("ENSEMBLE_TEMPERATURE", 1.0))
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 90))

    # ---------------- Embeddings ---------------- #
    # "auto"  -> OpenAI if a key exists, else sentence-transformers, else TF-IDF
    # "openai" | "sentence-transformers" | "tfidf"
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
    )
    local_embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
    )

    # ---------------- Retrieval ---------------- #
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 10))  # paper default K = 10

    # ---------------- YOLO segmentation ---------------- #
    yolo_weights: str = field(
        default_factory=lambda: os.getenv("YOLO_WEIGHTS", str(MODELS_DIR / "landslide_yolov8n_seg.pt"))
    )
    yolo_conf: float = field(default_factory=lambda: _env_float("YOLO_CONF", 0.25))  # paper Appendix A
    yolo_iou: float = field(default_factory=lambda: _env_float("YOLO_IOU", 0.70))
    yolo_imgsz: int = field(default_factory=lambda: _env_int("YOLO_IMGSZ", 640))
    # Bundled rather than left to Ultralytics, which would otherwise download
    # the weights into whatever the working directory happens to be.
    coco_weights: str = field(
        default_factory=lambda: os.getenv("COCO_WEIGHTS", str(MODELS_DIR / "yolov8n.pt"))
    )

    # ---------------- Geometry / Monte Carlo ---------------- #
    debris_deposition_angle_deg: float = field(
        default_factory=lambda: _env_float("DEBRIS_DEPOSITION_ANGLE_DEG", 25.0)  # GEO report value
    )
    monte_carlo_samples: int = field(default_factory=lambda: _env_int("MONTE_CARLO_SAMPLES", 10000))
    llm_ensemble_size: int = field(default_factory=lambda: _env_int("LLM_ENSEMBLE_SIZE", 30))  # paper

    # ---------------- Rainfall ---------------- #
    rainfall_window_days: int = field(default_factory=lambda: _env_int("RAINFALL_WINDOW_DAYS", 14))
    n_rainfall_points: int = field(default_factory=lambda: _env_int("N_RAINFALL_POINTS", 5))
    nominatim_url: str = field(
        default_factory=lambda: os.getenv(
            "NOMINATIM_URL", "https://nominatim.openstreetmap.org/search"
        )
    )
    open_meteo_url: str = field(
        default_factory=lambda: os.getenv(
            "OPEN_METEO_ARCHIVE_URL", "https://archive-api.open-meteo.com/v1/archive"
        )
    )
    http_user_agent: str = field(
        default_factory=lambda: os.getenv(
            "HTTP_USER_AGENT", "landslide-investigation-ai/1.0 (academic research project)"
        )
    )
    network_timeout_s: int = field(default_factory=lambda: _env_int("NETWORK_TIMEOUT_S", 30))

    # ---------------- Evaluation ---------------- #
    bertscore_model: str = field(
        default_factory=lambda: os.getenv("BERTSCORE_MODEL", "distilbert-base-uncased").strip()
    )
    enable_bertscore: bool = field(default_factory=lambda: _env_bool("ENABLE_BERTSCORE", True))

    # ---------------- App behaviour ---------------- #
    offline_mode: bool = field(default_factory=lambda: _env_bool("OFFLINE_MODE", False))

    # ------------------------------------------------------------------ #
    @property
    def llm_available(self) -> bool:
        """True when an OpenAI-compatible API key is configured."""
        return bool(self.openai_api_key) and not self.offline_mode

    @property
    def mode_label(self) -> str:
        return "API Mode (LLM enabled)" if self.llm_available else "Local Mode (no LLM API key)"

    def resolved_embedding_provider(self) -> str:
        """Resolve 'auto' to a concrete provider given the current environment."""
        if self.embedding_provider != "auto":
            return self.embedding_provider
        if self.llm_available:
            return "openai"
        try:
            import sentence_transformers  # noqa: F401

            return "sentence-transformers"
        except Exception:
            return "tfidf"


_SETTINGS: Settings | None = None


def get_settings(refresh: bool = False) -> Settings:
    """Return the process-wide :class:`Settings` singleton."""
    global _SETTINGS
    if _SETTINGS is None or refresh:
        _SETTINGS = Settings()
    return _SETTINGS
