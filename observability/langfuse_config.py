"""
LangFuse Observability
Gen AI Engineer owns: LLM tracking and observability
"""
from langfuse import Langfuse
from config.settings import settings
from typing import Dict, Any, Optional
import functools


class LangFuseObservability:
    """
    LangFuse integration for LLM observability.
    YOU configure how LLM calls are tracked!
    """

    def __init__(self):
        self.client = None
        self._initialize()

    def _initialize(self):
        """Initialize LangFuse client."""
        try:
            self.client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host
            )
            # Test connection
            self.client.auth_check()
            print(f"LangFuse connected: {settings.langfuse_host}")
        except Exception as e:
            print(f"LangFuse initialization failed: {e}")
            print("LLM tracking will be disabled.")
            self.client = None

    def create_trace(
        self,
        name: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[list] = None
    ):
        """
        Create a new trace for tracking a request.

        Args:
            name: Trace name (e.g., "chat", "rag_query")
            user_id: User identifier
            session_id: Session identifier
            metadata: Additional metadata
            tags: Tags for categorization

        Returns:
            Trace object or None if not initialized
        """
        if not self.client:
            return None

        try:
            trace = self.client.trace(
                name=name,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata or {},
                tags=tags or []
            )
            return trace
        except Exception as e:
            print(f"Error creating trace: {e}")
            return None

    def log_generation(
        self,
        trace,
        name: str,
        model: str,
        input_text: str,
        output_text: str,
        usage: Optional[Dict[str, int]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log an LLM generation to a trace.

        Args:
            trace: Parent trace object
            name: Generation name
            model: Model used
            input_text: Input prompt
            output_text: Generated output
            usage: Token usage dict (prompt_tokens, completion_tokens, total_tokens)
            metadata: Additional metadata
        """
        if not trace:
            return

        try:
            trace.generation(
                name=name,
                model=model,
                input=input_text,
                output=output_text,
                usage=usage,
                metadata=metadata or {}
            )
        except Exception as e:
            print(f"Error logging generation: {e}")

    def log_span(
        self,
        trace,
        name: str,
        input_data: Any = None,
        output_data: Any = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log a span (non-LLM operation) to a trace.

        Args:
            trace: Parent trace object
            name: Span name
            input_data: Input data
            output_data: Output data
            metadata: Additional metadata
        """
        if not trace:
            return

        try:
            trace.span(
                name=name,
                input=input_data,
                output=output_data,
                metadata=metadata or {}
            )
        except Exception as e:
            print(f"Error logging span: {e}")

    def flush(self):
        """Flush pending events to LangFuse."""
        if self.client:
            try:
                self.client.flush()
            except Exception as e:
                print(f"Error flushing LangFuse: {e}")

    def shutdown(self):
        """Shutdown LangFuse client gracefully."""
        if self.client:
            try:
                self.client.shutdown()
            except Exception as e:
                print(f"Error shutting down LangFuse: {e}")


# Global instance
langfuse_obs = LangFuseObservability()


# Decorator for easy tracing
def traced(name: str = None, capture_input: bool = True, capture_output: bool = True):
    """
    Decorator to trace a function with LangFuse.

    Usage:
        @traced("my_function")
        def my_function(arg1, arg2):
            return result
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            trace_name = name or func.__name__

            if not langfuse_obs.client:
                return func(*args, **kwargs)

            trace = langfuse_obs.create_trace(
                name=trace_name,
                metadata={"function": func.__name__}
            )

            try:
                if capture_input:
                    langfuse_obs.log_span(
                        trace,
                        name="input",
                        input_data={"args": str(args)[:500], "kwargs": str(kwargs)[:500]}
                    )

                result = func(*args, **kwargs)

                if capture_output:
                    langfuse_obs.log_span(
                        trace,
                        name="output",
                        output_data=str(result)[:1000]
                    )

                return result

            except Exception as e:
                if trace:
                    langfuse_obs.log_span(
                        trace,
                        name="error",
                        metadata={"error": str(e)}
                    )
                raise

        return wrapper
    return decorator
