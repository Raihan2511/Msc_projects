import os
from typing import Any, Dict

# ── Langfuse disabled ──────────────────────────────────────────────────────
# Prompts are now hardcoded locally in config/*.py files.
# Uncomment the block below to re-enable Langfuse prompt management.
# from langfuse import Langfuse
# from config.config_loader import get_secrets
#
# secrets = get_secrets()
#
# def get_langfuse() -> Langfuse:
#     return Langfuse(
#         public_key=secrets.get("LANGFUSE_PUBLIC_KEY"),
#         secret_key=secrets.get("LANGFUSE_SECRET_KEY"),
#         host=secrets.get("LANGFUSE_HOST"),
#     )
#
# def get_prompt_template(prompt_name: str):
#     return get_langfuse().get_prompt(prompt_name)
#
# def compile_prompt(prompt_name: str, **kwargs: Any) -> Any:
#     return get_prompt_template(prompt_name).compile(**kwargs)


def compile_prompt(prompt_name: str, **kwargs: Any) -> str:
    """Stub — prompts are now inlined in the config files."""
    return ""


def preload_prompts(prompt_names: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return {identifier: "" for identifier in prompt_names}
