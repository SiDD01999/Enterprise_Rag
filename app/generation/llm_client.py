import asyncio
import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Type, TypeVar
import httpx
from pydantic import BaseModel, ValidationError

DEFAULT_GEMINI_API_KEY = ""
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResult:
    """Standardized container for LLM generation results across providers."""
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str


class LLMClientError(Exception):
    """Base exception for LLM provider errors."""
    pass


class LLMTimeoutError(LLMClientError):
    """Exception raised when an LLM provider request times out."""
    pass


class StructuredOutputError(LLMClientError):
    """Exception raised when LLM response fails validation against target Pydantic schema."""

    def __init__(self, message: str, raw_output: str, validation_errors: Optional[Any] = None):
        super().__init__(message)
        self.raw_output = raw_output
        self.validation_errors = validation_errors


def clean_json_markdown(text: str) -> str:
    """Strips markdown code fences (e.g. ```json ... ```) from LLM output."""
    trimmed = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", trimmed, re.DOTALL)
    if match:
        return match.group(1).strip()
    return trimmed


class BaseLLMClient(ABC):
    """Abstract base class defining enterprise LLM provider capabilities."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        """Non-streaming raw generation with optional multi-turn history."""
        pass

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncIterator[str]:
        """Streaming token-by-token async generator with optional multi-turn history."""
        pass

    @abstractmethod
    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
    ) -> Tuple[T, LLMResult]:
        """Guaranteed schema enforcement with Pydantic runtime validation."""
        pass


class GeminiClient(BaseLLMClient):
    """Client wrapper for Google Gemini REST API supporting streaming & structured outputs."""

    def __init__(
        self,
        api_key: str = DEFAULT_GEMINI_API_KEY,
        model: str = "gemini-3-flash-preview",
        timeout_seconds: float = 30.0,
    ):
        self.api_key = api_key or DEFAULT_GEMINI_API_KEY
        self.model = model
        self.timeout_seconds = timeout_seconds

    def _build_base_payload(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        contents = []
        if history:
            for msg in history:
                role = "model" if msg.get("role") == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload: Dict[str, Any] = {"contents": contents}
        if system_prompt:
            payload["system_instruction"] = {
                "parts": [{"text": system_prompt}]
            }
        return payload

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = self._build_base_payload(prompt, system_prompt, history)

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload)

            if response.status_code != 200:
                raise LLMClientError(
                    f"Gemini API returned status {response.status_code}: {response.text}"
                )

            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise LLMClientError("Gemini returned no candidates in the response.")

            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts)

            usage = data.get("usageMetadata", {})
            prompt_tokens = usage.get("promptTokenCount", 0)
            completion_tokens = usage.get("candidatesTokenCount", 0)
            total_tokens = usage.get("totalTokenCount", prompt_tokens + completion_tokens)

            return LLMResult(
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                model=self.model,
            )

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Gemini request timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.RequestError as exc:
            raise LLMClientError(
                f"Network error communicating with Gemini API: {exc}"
            ) from exc

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncIterator[str]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:streamGenerateContent?key={self.api_key}&alt=sse"
        )
        payload = self._build_base_payload(prompt, system_prompt, history)

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code != 200:
                        err_body = await response.aread()
                        raise LLMClientError(
                            f"Gemini stream returned status {response.status_code}: {err_body.decode('utf-8')}"
                        )

                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data: "):
                            raw_data = line[6:].strip()
                            if raw_data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(raw_data)
                                candidates = chunk.get("candidates", [])
                                if candidates:
                                    parts = candidates[0].get("content", {}).get("parts", [])
                                    for part in parts:
                                        chunk_text = part.get("text", "")
                                        if chunk_text:
                                            yield chunk_text
                            except json.JSONDecodeError:
                                continue

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Gemini stream timed out after {self.timeout_seconds}s.") from exc
        except httpx.RequestError as exc:
            raise LLMClientError(f"Network error during streaming: {exc}") from exc

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
    ) -> Tuple[T, LLMResult]:
        # Enforce JSON output via generationConfig
        schema_json = json.dumps(response_model.model_json_schema())
        enforced_system = (
            f"{system_prompt}\n" if system_prompt else ""
        ) + f"You must respond with valid JSON strictly conforming to this JSON Schema:\n{schema_json}"

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = self._build_base_payload(prompt, enforced_system)
        payload["generationConfig"] = {"responseMimeType": "application/json"}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload)

            if response.status_code != 200:
                raise LLMClientError(
                    f"Gemini API returned status {response.status_code}: {response.text}"
                )

            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise LLMClientError("Gemini returned no candidates in structured response.")

            parts = candidates[0].get("content", {}).get("parts", [])
            raw_text = "".join(part.get("text", "") for part in parts)
            cleaned_text = clean_json_markdown(raw_text)

            # Strict Pydantic validation
            try:
                validated_data = response_model.model_validate_json(cleaned_text)
            except ValidationError as val_err:
                raise StructuredOutputError(
                    f"LLM output failed Pydantic validation for {response_model.__name__}",
                    raw_output=raw_text,
                    validation_errors=val_err.errors(),
                ) from val_err
            except json.JSONDecodeError as json_err:
                raise StructuredOutputError(
                    f"LLM output is not valid JSON for {response_model.__name__}",
                    raw_output=raw_text,
                ) from json_err

            usage = data.get("usageMetadata", {})
            prompt_tokens = usage.get("promptTokenCount", 0)
            completion_tokens = usage.get("candidatesTokenCount", 0)
            total_tokens = usage.get("totalTokenCount", prompt_tokens + completion_tokens)

            result = LLMResult(
                text=raw_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                model=self.model,
            )
            return validated_data, result

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Gemini structured call timed out after {self.timeout_seconds}s.") from exc
        except httpx.RequestError as exc:
            raise LLMClientError(f"Network error in structured call: {exc}") from exc


class OpenAICompatibleClient(BaseLLMClient):
    """Client for OpenAI and any OpenAI-compatible API (Groq, Together, OpenRouter, vLLM)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _build_messages(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> list:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history:
            for msg in history:
                messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt, history),
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload, headers=headers)

            if response.status_code != 200:
                raise LLMClientError(
                    f"Provider returned status {response.status_code}: {response.text}"
                )

            data = response.json()
            choices = data.get("choices", [])
            if not choices:
                raise LLMClientError("Provider response contained no choices.")

            text = choices[0].get("message", {}).get("content", "")
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

            return LLMResult(
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                model=self.model,
            )

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"LLM request timed out after {self.timeout_seconds}s.") from exc
        except httpx.RequestError as exc:
            raise LLMClientError(f"Network error communicating with LLM provider: {exc}") from exc

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncIterator[str]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt, history),
            "stream": True,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code != 200:
                        err_body = await response.aread()
                        raise LLMClientError(f"Stream returned status {response.status_code}: {err_body.decode('utf-8')}")

                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                            delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                            if delta:
                                yield delta
                        except json.JSONDecodeError:
                            continue

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Stream request timed out after {self.timeout_seconds}s.") from exc
        except httpx.RequestError as exc:
            raise LLMClientError(f"Network error during stream: {exc}") from exc

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
    ) -> Tuple[T, LLMResult]:
        schema_json = json.dumps(response_model.model_json_schema())
        enforced_system = (
            f"{system_prompt}\n" if system_prompt else ""
        ) + f"You must respond with valid JSON strictly conforming to this JSON Schema:\n{schema_json}"

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": self._build_messages(prompt, enforced_system),
            "response_format": {"type": "json_object"},
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload, headers=headers)

            if response.status_code != 200:
                raise LLMClientError(f"Provider returned status {response.status_code}: {response.text}")

            data = response.json()
            raw_text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            cleaned = clean_json_markdown(raw_text)

            try:
                validated = response_model.model_validate_json(cleaned)
            except (ValidationError, json.JSONDecodeError) as err:
                raise StructuredOutputError(
                    f"LLM output failed Pydantic validation for {response_model.__name__}",
                    raw_output=raw_text,
                ) from err

            usage = data.get("usage", {})
            result = LLMResult(
                text=raw_text,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                model=self.model,
            )
            return validated, result

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Timeout in structured output: {exc}") from exc
        except httpx.RequestError as exc:
            raise LLMClientError(f"Network error in structured output: {exc}") from exc


class MockLLMClient(BaseLLMClient):
    """Mock client for deterministic local testing without external network dependencies."""

    def __init__(self, model: str = "mock-model", timeout_seconds: float = 30.0):
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        await asyncio.sleep(0.02)
        text = f"Mock response to: '{prompt}'"
        return LLMResult(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            total_tokens=len(prompt.split()) + len(text.split()),
            model=self.model,
        )

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncIterator[str]:
        tokens = ["This ", "is ", "a ", "mocked ", "streaming ", "response."]
        for token in tokens:
            await asyncio.sleep(0.03)
            yield token

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
    ) -> Tuple[T, LLMResult]:
        await asyncio.sleep(0.02)
        # Attempt to synthesize sample data matching model fields
        sample_dict: Dict[str, Any] = {}
        for field_name, field_info in response_model.model_fields.items():
            if field_name == "sentiment":
                sample_dict[field_name] = "positive"
            elif field_name == "confidence_score":
                sample_dict[field_name] = 0.95
            elif field_name == "summary":
                sample_dict[field_name] = f"Sample summary for: {prompt[:30]}"
            elif field_name == "key_points":
                sample_dict[field_name] = ["Point 1", "Point 2"]
            else:
                sample_dict[field_name] = "mock_value"

        validated = response_model.model_validate(sample_dict)
        raw_text = json.dumps(sample_dict)
        result = LLMResult(
            text=raw_text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(raw_text.split()),
            total_tokens=len(prompt.split()) + len(raw_text.split()),
            model=self.model,
        )
        return validated, result


def get_llm_client() -> BaseLLMClient:
    """Factory function initializing the appropriate LLM client from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", "30.0"))

    if provider == "mock":
        model = os.getenv("LLM_MODEL", "mock-model").strip()
        return MockLLMClient(model=model, timeout_seconds=timeout_seconds)

    if provider == "gemini":
        api_key = (
            os.getenv("GEMINI_API_KEY")
            or os.getenv("LLM_API_KEY")
            or DEFAULT_GEMINI_API_KEY
        ).strip()
        model = os.getenv("LLM_MODEL", "gemini-3-flash-preview").strip()
        return GeminiClient(api_key=api_key, model=model, timeout_seconds=timeout_seconds)

    if provider in ("openai", "openai_compatible"):
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "LLM_API_KEY environment variable is required when LLM_PROVIDER is 'openai'."
            )
        model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
        return OpenAICompatibleClient(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Supported options: 'gemini', 'openai', 'mock'."
    )
