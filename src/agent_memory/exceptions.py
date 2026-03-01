"""Custom exceptions for the agent memory layer."""


class AgentMemoryError(Exception):
    """Base exception for agent memory operations."""


class SessionNotFoundError(AgentMemoryError):
    """Raised when a session ID does not exist or has expired."""


class StoreUnavailableError(AgentMemoryError):
    """Raised when the Redis store is unreachable."""
