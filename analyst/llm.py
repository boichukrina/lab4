"""Обгортка над Gemini API: один метод generate_json, який завжди повертає валідовану pydantic-модель."""
from __future__ import annotations

import json
import time
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# flash-lite: відповідає за секунди і має більший безкоштовний ліміт, ніж flash
DEFAULT_MODEL = "gemini-3.5-flash-lite"
REQUEST_TIMEOUT_S = 90
# запасні моделі, якщо основна перевантажена (503 «high demand» трапляється часто)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]


class LLMError(RuntimeError):
    """Помилка звернення до моделі, зрозуміла користувачу."""


def _log(msg: str) -> None:
    # видно у вікні терміналу, де запущено streamlit — зручно для діагностики
    print(f"[gemini {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class GeminiLLM:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, temperature: float = 0.2):
        if not api_key:
            raise LLMError("Не задано GEMINI_API_KEY. Додай ключ у файл .env або в бічну панель.")
        from google import genai  # імпорт тут, щоб тести працювали без мережі
        from google.genai import types

        self.client = genai.Client(api_key=api_key,
                                   http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000))
        self.model = model
        self.temperature = temperature
        self.calls = 0
        # Для аналітики глибокі «роздуми» моделі не потрібні, а вони сповільнюють відповідь у рази
        self.use_low_thinking = True
        self.used_model = model

    def _config(self, system: str, schema: type[BaseModel]):
        from google.genai import types

        kwargs = dict(system_instruction=system, response_mime_type="application/json",
                      response_schema=schema, temperature=self.temperature)
        if self.use_low_thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")
        return types.GenerateContentConfig(**kwargs)

    def generate_json(self, system: str, user: str, schema: type[T], retries: int = 3) -> T:
        """retries — спроби на одну модель. Якщо модель перевантажена (503/504/таймаут),
        переходимо на наступну з FALLBACK_MODELS, щоб користувач не чекав хвилинами."""
        from google.genai import errors

        chain = [self.model] + [m for m in FALLBACK_MODELS if m != self.model]
        last_error: Exception | None = None
        for model in chain:
            for attempt in range(retries):
                t0 = time.time()
                try:
                    self.calls += 1
                    _log(f"{schema.__name__}: {model}, спроба {attempt + 1}, промпт {len(user):,} символів")
                    resp = self.client.models.generate_content(model=model, contents=user,
                                                               config=self._config(system, schema))
                    _log(f"{schema.__name__}: відповідь від {model} за {time.time() - t0:.1f} с")
                    result = schema.model_validate_json(resp.text or "")
                    self.used_model = model
                    return result
                except ValidationError as e:  # JSON не тієї форми — повторюємо
                    _log(f"{schema.__name__}: невалідний JSON, повторюю")
                    last_error = e
                except errors.APIError as e:
                    last_error = e
                    _log(f"{schema.__name__}: помилка API {e.code}: {e.message}")
                    if e.code == 400 and self.use_low_thinking and "think" in str(e.message).lower():
                        self.use_low_thinking = False  # модель не підтримує thinking_level
                        continue
                    if e.code in (400, 401, 403):
                        raise LLMError(f"Gemini відхилив запит ({e.code}): перевір ключ. {e.message}") from e
                    if e.code == 404:
                        break  # моделі немає — наступна в ланцюжку
                    if e.code == 429 and "per day" in str(e.message).lower():
                        break  # денний ліміт безкоштовного тарифу — чекати марно, інша модель
                    if e.code == 504:
                        break  # сервер не встиг — одразу пробуємо іншу модель
                    if e.code in (429, 500, 503) and attempt < retries - 1:
                        time.sleep(2 ** attempt * 3)
                        continue
                except Exception as e:  # таймаут читання, мережа
                    last_error = e
                    _log(f"{schema.__name__}: {type(e).__name__}: {e} (через {time.time() - t0:.0f} с)")
                    if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
                        break
            _log(f"{schema.__name__}: {model} недоступна, переходжу на наступну модель")
        if isinstance(last_error, errors.APIError) and last_error.code == 429:
            raise LLMError("Перевищено ліміт запитів безкоштовного тарифу Gemini. Зачекай хвилину.")
        raise LLMError(f"Жодна модель не відповіла ({', '.join(chain)}). Остання помилка: {last_error}")

    def list_models(self) -> list[str]:
        names = []
        for m in self.client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                names.append(m.name.removeprefix("models/"))
        return sorted(n for n in names if "gemini" in n)


class FakeLLM:
    """Підставна модель для тестів і демо без ключа: повертає заздалегідь задані відповіді."""

    def __init__(self, responder: Callable[[str, str, type], dict] | list[dict]):
        self.responder = responder
        self.calls = 0
        self.prompts: list[tuple[str, str]] = []

    def generate_json(self, system: str, user: str, schema: type[T], retries: int = 3) -> T:
        self.calls += 1
        self.prompts.append((system, user))
        if callable(self.responder):
            data = self.responder(system, user, schema)
        else:
            data = self.responder.pop(0)
        return schema.model_validate_json(json.dumps(data, ensure_ascii=False))
