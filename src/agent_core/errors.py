"""Custom exceptions for agent_core."""


class LLMContextOverflowError(Exception):
    """Raised when the LLM reports context length exceeded."""
