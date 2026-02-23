"""
LLM Client
Gen AI Engineer owns: LLM interaction and configuration
"""
from openai import OpenAI
from typing import Optional, Dict, Any, List
from config.settings import settings


class LLMClient:
    """
    Wrapper for LLM interactions with LangFuse tracing.
    """

    def __init__(self):
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.default_model = settings.chat_model
        self.default_temperature = settings.chat_temperature
        self.default_max_tokens = settings.max_tokens

        # Initialize LangFuse for tracing
        self.langfuse = None
        self._init_langfuse()

    def _init_langfuse(self):
        """Initialize LangFuse client for tracing."""
        try:
            from langfuse import Langfuse
            self.langfuse = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host
            )
            self.langfuse.auth_check()
        except Exception as e:
            print(f"LangFuse not available: {e}")
            self.langfuse = None

    def generate(
        self,
        prompt: str,
        system_message: str = None,
        temperature: float = None,
        max_tokens: int = None,
        model: str = None,
        trace_name: str = "llm_generate"
    ) -> str:
        """
        Generate text using LLM with LangFuse tracing.
        """
        messages = []

        if system_message:
            messages.append({"role": "system", "content": system_message})

        messages.append({"role": "user", "content": prompt})

        used_model = model or self.default_model
        used_temp = temperature or self.default_temperature
        used_max_tokens = max_tokens or self.default_max_tokens

        # Create LangFuse generation trace
        generation = None
        if self.langfuse:
            try:
                generation = self.langfuse.start_observation(
                    as_type='generation',
                    name=trace_name,
                    model=used_model,
                    input=messages,
                    model_parameters={
                        "temperature": used_temp,
                        "max_tokens": used_max_tokens
                    }
                )
            except Exception:
                pass

        try:
            response = self.client.chat.completions.create(
                model=used_model,
                messages=messages,
                temperature=used_temp,
                max_tokens=used_max_tokens
            )

            result = response.choices[0].message.content

            # Log to LangFuse
            if generation:
                try:
                    generation.update(
                        output=result,
                        usage={
                            "input": response.usage.prompt_tokens,
                            "output": response.usage.completion_tokens
                        }
                    )
                    generation.end()
                    self.langfuse.flush()
                except Exception:
                    pass

            return result

        except Exception as e:
            if generation:
                try:
                    generation.update(metadata={"error": str(e)})
                    generation.end()
                except Exception:
                    pass
            print(f"Error generating text: {e}")
            raise

    def generate_with_history(
        self,
        messages: List[Dict[str, str]],
        temperature: float = None,
        max_tokens: int = None,
        model: str = None,
        trace_name: str = "llm_chat"
    ) -> str:
        """
        Generate text with conversation history and LangFuse tracing.
        """
        used_model = model or self.default_model
        used_temp = temperature or self.default_temperature
        used_max_tokens = max_tokens or self.default_max_tokens

        # Create LangFuse generation trace
        generation = None
        if self.langfuse:
            try:
                generation = self.langfuse.start_observation(
                    as_type='generation',
                    name=trace_name,
                    model=used_model,
                    input=messages,
                    model_parameters={
                        "temperature": used_temp,
                        "max_tokens": used_max_tokens
                    }
                )
            except Exception:
                pass

        try:
            response = self.client.chat.completions.create(
                model=used_model,
                messages=messages,
                temperature=used_temp,
                max_tokens=used_max_tokens
            )

            result = response.choices[0].message.content

            # Log to LangFuse
            if generation:
                try:
                    generation.update(
                        output=result,
                        usage={
                            "input": response.usage.prompt_tokens,
                            "output": response.usage.completion_tokens
                        }
                    )
                    generation.end()
                    self.langfuse.flush()
                except Exception:
                    pass

            return result

        except Exception as e:
            if generation:
                try:
                    generation.update(metadata={"error": str(e)})
                    generation.end()
                except Exception:
                    pass
            print(f"Error generating text with history: {e}")
            raise

    def generate_streaming(
        self,
        prompt: str,
        system_message: str = None,
        temperature: float = None,
        model: str = None
    ):
        """
        Generate text with streaming response.
        """
        messages = []

        if system_message:
            messages.append({"role": "system", "content": system_message})

        messages.append({"role": "user", "content": prompt})

        try:
            stream = self.client.chat.completions.create(
                model=model or self.default_model,
                messages=messages,
                temperature=temperature or self.default_temperature,
                stream=True
            )

            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            print(f"Error in streaming generation: {e}")
            raise

    def flush_langfuse(self):
        """Flush LangFuse events."""
        if self.langfuse:
            try:
                self.langfuse.flush()
            except Exception:
                pass


# Global instance
llm_client = LLMClient()
