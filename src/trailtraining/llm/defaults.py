"""Default OpenRouter models: one place, matching the README recommendation.

Override per profile with TRAILTRAINING_LLM_MODEL / TRAILTRAINING_SOFT_EVAL_MODEL,
or per command with --model / --soft-eval-model.
"""

from __future__ import annotations

# Generation needs reliable structured JSON output through OpenRouter's Responses API.
DEFAULT_GENERATION_MODEL = "openai/gpt-5.4-mini"

# The evaluator should be a different model family than the generator.
DEFAULT_SOFT_EVAL_MODEL = "anthropic/claude-haiku-4.5"
