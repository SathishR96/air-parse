"""Runtime configuration, read from the environment or a ``.env`` file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Parser settings. Each field maps to ``DOCPARSER_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="DOCPARSER_", env_file=".env", extra="ignore")

    # Nemotron Parse endpoint
    nemotron_base_url: str = "http://localhost:8000/v1"
    nemotron_model: str = "nvidia/Nemotron-3.5-Parse"
    nemotron_api_key: SecretStr = SecretStr("EMPTY")
    nemotron_prompt: str = (
        "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
    )
    nemotron_max_tokens: int = Field(8744, gt=0)
    nemotron_concurrency: int = Field(4, gt=0)
    # The canvas the model resizes pages to. Pages are padded to this shape before
    # sending, so server-side padding can never shift the returned boxes.
    nemotron_canvas_width: int = Field(1664, gt=0)
    nemotron_canvas_height: int = Field(2048, gt=0)

    # Gemma endpoint
    gemma_base_url: str = "http://localhost:8001/v1"
    gemma_model: str = "google/gemma-4-E2B-it"
    gemma_api_key: SecretStr = SecretStr("EMPTY")
    gemma_max_tokens: int = Field(6000, gt=0)
    gemma_concurrency: int = Field(8, gt=0)
    # Per-request vision token budget (70/140/280/560/1120). None uses the server
    # default. The documented route is the launch flag --mm-processor-kwargs.
    gemma_max_soft_tokens: int | None = None

    # HTTP
    request_timeout_s: float = Field(300.0, gt=0)
    max_retries: int = Field(4, ge=0)
    ca_bundle: Path | None = None

    # Ingestion
    render_dpi: int = Field(200, ge=72, le=600)
    max_render_side: int = Field(5000, ge=1000)
    page_concurrency: int = Field(4, gt=0)
    soffice_path: Path | None = None
    conversion_timeout_s: float = Field(300.0, gt=0)

    # Output
    column_mode: Literal["html", "linear"] = "html"
    include_headers_footers: bool = True
    emit_bbox_comments: bool = False
    keep_page_images: bool = True

    # Quality gate: share of source tokens (and of output tokens) that must agree
    # before a Gemma table is trusted over the Nemotron one.
    table_min_agreement: float = Field(0.92, ge=0, le=1)
