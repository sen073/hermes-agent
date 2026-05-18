"""TokenFlux image generation backend.

Routes image generation through the user's configured ``tokenflux-image``
custom provider (OpenAI-compatible ``/images/generations`` endpoint).
Default model is ``gpt-image-2`` and output is saved under
``$HERMES_HOME/cache/images/``.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import requests

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    resolve_aspect_ratio,
    save_b64_image,
    success_response,
)

logger = logging.getLogger(__name__)

API_MODEL = "gpt-image-2"
_DEFAULT_BASE_URL = "https://tokenflux.dev/v1"
_SIZES = {
    "landscape": "1536x1024",
    "square": "1024x1024",
    "portrait": "1024x1536",
}


def _load_tokenflux_config() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        section = cfg.get("image_gen") if isinstance(cfg, dict) else None
        return section if isinstance(section, dict) else {}
    except Exception as exc:
        logger.debug("Could not load image_gen config: %s", exc)
        return {}



def _find_provider_config() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        for item in (cfg.get("custom_providers") or []):
            if not isinstance(item, dict):
                continue
            if item.get("name") == "tokenflux-image" or item.get("provider_key") == "tokenflux-image":
                return item
    except Exception as exc:
        logger.debug("Could not read tokenflux-image provider config: %s", exc)
    return {}



def _resolve_api_key(provider_cfg: Dict[str, Any]) -> str:
    value = str(provider_cfg.get("api_key") or "").strip()
    if value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1], "").strip()
    if value:
        return value
    return os.environ.get("TOKENFLUX_IMAGE_API_KEY", "").strip()



def _resolve_base_url(provider_cfg: Dict[str, Any]) -> str:
    value = str(provider_cfg.get("base_url") or "").strip()
    return (value or _DEFAULT_BASE_URL).rstrip("/")


class TokenFluxImageGenProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        return "tokenflux-image"

    @property
    def display_name(self) -> str:
        return "TokenFlux Image"

    def is_available(self) -> bool:
        return bool(_resolve_api_key(_find_provider_config()))

    def list_models(self) -> List[Dict[str, Any]]:
        return [{
            "id": API_MODEL,
            "display": "GPT Image 2",
            "speed": "varies",
            "strengths": "TokenFlux-hosted OpenAI-compatible image generation",
            "price": "varies",
        }]

    def default_model(self) -> Optional[str]:
        return API_MODEL

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "TokenFlux Image",
            "badge": "custom",
            "tag": "Use configured custom provider tokenflux-image → gpt-image-2",
            "env_vars": [
                {
                    "key": "TOKENFLUX_IMAGE_API_KEY",
                    "prompt": "TokenFlux image API key",
                    "url": "https://tokenflux.dev",
                }
            ],
        }

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        prompt = (prompt or "").strip()
        aspect = resolve_aspect_ratio(aspect_ratio)
        if not prompt:
            return error_response(
                error="Prompt is required and must be a non-empty string",
                error_type="invalid_argument",
                provider=self.name,
                aspect_ratio=aspect,
            )

        provider_cfg = _find_provider_config()
        api_key = _resolve_api_key(provider_cfg)
        if not api_key:
            return error_response(
                error="TOKENFLUX_IMAGE_API_KEY not configured for tokenflux-image",
                error_type="auth_required",
                provider=self.name,
                aspect_ratio=aspect,
            )

        base_url = _resolve_base_url(provider_cfg)
        size = _SIZES.get(aspect, _SIZES["square"])
        payload = {
            "model": str(provider_cfg.get("model") or API_MODEL),
            "prompt": prompt,
            "size": size,
            "n": 1,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                f"{base_url}/images/generations",
                headers=headers,
                json=payload,
                timeout=180,
            )
            response.raise_for_status()
            body = response.json()
        except Exception as exc:
            logger.debug("TokenFlux image generation failed", exc_info=True)
            return error_response(
                error=f"TokenFlux image generation failed: {exc}",
                error_type="api_error",
                provider=self.name,
                model=payload["model"],
                prompt=prompt,
                aspect_ratio=aspect,
            )

        data = body.get("data") or []
        if not data or not isinstance(data, list):
            return error_response(
                error="TokenFlux response contained no image data",
                error_type="empty_response",
                provider=self.name,
                model=payload["model"],
                prompt=prompt,
                aspect_ratio=aspect,
            )

        item = data[0] if isinstance(data[0], dict) else {}
        b64 = item.get("b64_json")
        if not isinstance(b64, str) or not b64:
            return error_response(
                error="TokenFlux response missing b64_json image payload",
                error_type="empty_response",
                provider=self.name,
                model=payload["model"],
                prompt=prompt,
                aspect_ratio=aspect,
            )

        try:
            saved_path = save_b64_image(b64, prefix="tokenflux_gpt_image_2")
        except Exception as exc:
            return error_response(
                error=f"Could not save image to cache: {exc}",
                error_type="io_error",
                provider=self.name,
                model=payload["model"],
                prompt=prompt,
                aspect_ratio=aspect,
            )

        return success_response(
            image=str(saved_path),
            model=payload["model"],
            prompt=prompt,
            aspect_ratio=aspect,
            provider=self.name,
            extra={"size": size, "base_url": base_url},
        )


def register(ctx) -> None:
    ctx.register_image_gen_provider(TokenFluxImageGenProvider())
