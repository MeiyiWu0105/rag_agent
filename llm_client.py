"""Shared Ollama / OpenAI-compatible chat adapter. Embeddings stay independent."""
import copy
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import urlsplit

import httpx


PROVIDERS = {
    "ollama": {"label": "Ollama 本地", "base_url": os.getenv("OLLAMA_URL", "http://localhost:11434")},
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1"},
    "deepseek": {"label": "DeepSeek", "base_url": "https://api.deepseek.com"},
    "qwen": {"label": "通义千问 / 百炼", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"},
    "siliconflow": {"label": "硅基流动（多模型）", "base_url": "https://api.siliconflow.cn/v1"},
    "glm": {"label": "智谱 GLM", "base_url": "https://open.bigmodel.cn/api/paas/v4"},
    "moonshot": {"label": "Kimi / Moonshot", "base_url": "https://api.moonshot.cn/v1"},
    "gemini": {"label": "Google Gemini（兼容接口）", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai"},
    "openrouter": {"label": "OpenRouter（多模型）", "base_url": "https://openrouter.ai/api/v1"},
    "custom": {"label": "自定义 OpenAI 兼容服务", "base_url": ""},
}


class ModelError(RuntimeError):
    """Safe to expose: never include upstream bodies, URLs or credentials."""


def validate_url(value):
    value = value.strip().rstrip("/")
    try:
        parts = urlsplit(value)
        parts.port  # Validate malformed or out-of-range ports before HTTPX sees them.
    except ValueError:
        raise ModelError("Base URL 格式不正确。") from None
    if (parts.scheme not in {"http", "https"} or not parts.hostname
            or parts.username or parts.password or parts.query or parts.fragment
            or any(char.isspace() for char in value)):
        raise ModelError("Base URL 必须是 HTTP(S) 服务地址，不能包含密钥、查询参数或账号密码。")
    return value


class ModelConfig:
    def __init__(self, path=None, providers=None, default_model=None, separate_active=False):
        self.separate_active = separate_active
        self.providers = PROVIDERS if providers is None else providers
        self.path = Path(path or os.getenv("MODEL_CONFIG_PATH", str(Path(__file__).parent / "model_config.json")))
        self._lock = threading.RLock()
        self._data = {"provider": "ollama", "profiles": {
            key: {"base_url": value["base_url"], "model": value.get("default_model", ""), "api_key": ""}
            for key, value in self.providers.items()
        }}
        self._data["profiles"]["ollama"]["model"] = default_model if default_model is not None else os.getenv("LLM_MODEL", "qwen2.5:7b")
        data = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if data.get("provider") in self.providers:
                    self._data["provider"] = data["provider"]
                for provider, profile in data.get("profiles", {}).items():
                    if provider in self.providers:
                        self._data["profiles"][provider].update({
                            k: v for k, v in profile.items()
                            if k in {"base_url", "model", "api_key"} and isinstance(v, str)
                        })
            except (ValueError, OSError, AttributeError, TypeError):
                raise ModelError("无法读取后端模型配置，请检查 model_config.json。") from None

        if self.separate_active:
            active = data.get("active")
            if active is not None:
                if (not isinstance(active, dict) or active.get("provider") not in self.providers
                        or any(not isinstance(active.get(key), str) for key in ("model", "base_url", "api_key"))):
                    raise ModelError("当前生效的向量模型配置损坏，请检查后端配置文件。")
                self._data["active"] = {key: active[key] for key in ("provider", "model", "base_url", "api_key")}
            else:
                provider = self._data["provider"]
                self._data["active"] = dict(self._data["profiles"][provider], provider=provider)

    def snapshot(self, provider=None, model=None, require_model=True, require_key=True):
        with self._lock:
            use_active = provider is None and self.separate_active
            provider = provider or self._data["provider"]
            if provider not in self.providers:
                raise ModelError("不支持的模型服务商。")
            result = dict(self._data["active"]) if use_active else dict(self._data["profiles"][provider], provider=provider)
        result["base_url"] = validate_url(result["base_url"])
        if model is not None:
            result["model"] = model.strip()
        if require_model and not result["model"]:
            raise ModelError("请先选择或填写模型名称。")
        if require_key and provider != "ollama" and not result["api_key"]:
            raise ModelError("请先保存该服务商的 API Key。")
        return result

    def public(self):
        with self._lock:
            result = {"provider": self._data["provider"], "providers": [
                {"id": key, "label": info["label"],
                 "base_url": self._data["profiles"][key]["base_url"],
                 "model": self._data["profiles"][key]["model"],
                 "api_key_configured": bool(self._data["profiles"][key]["api_key"])}
                for key, info in self.providers.items()
            ]}

            if self.separate_active:
                active = self._data["active"]
                result["active"] = {key: active[key] for key in ("provider", "base_url", "model")}
                result["active"]["api_key_configured"] = bool(active["api_key"])
            return result

    def preview(self, provider, base_url, model=None, api_key=None, clear_api_key=False, activate=False):
        data = self._candidate(provider, base_url, model, api_key, clear_api_key, activate)
        return dict(data["profiles"][provider], provider=provider)

    def _candidate(self, provider, base_url, model=None, api_key=None, clear_api_key=False, activate=False):
        if provider not in self.providers:
            raise ModelError("不支持的模型服务商。")
        base_url = validate_url(base_url)
        with self._lock:
            data = copy.deepcopy(self._data)
            profile = data["profiles"][provider]
            # Never silently forward an existing credential to a changed endpoint.
            if base_url != profile["base_url"]:
                profile["api_key"] = ""
            profile["base_url"] = base_url
            if clear_api_key:
                profile["api_key"] = ""
            elif api_key and api_key.strip():
                if any(c in api_key for c in "\r\n"):
                    raise ModelError("API Key 不能包含换行。")
                profile["api_key"] = api_key.strip()
            if model is not None:
                profile["model"] = model.strip()
            if activate:
                if not profile["model"]:
                    raise ModelError("请先选择或填写模型名称。")
                if provider != "ollama" and not profile["api_key"]:
                    raise ModelError("请先保存 API Key。")
                data["provider"] = provider
            if self.separate_active:
                active = data["active"]
                if activate:
                    data["active"] = dict(profile, provider=provider)
                elif clear_api_key and active["provider"] == provider:
                    active["api_key"] = ""
            return data

    def update(self, provider, base_url, model=None, api_key=None, clear_api_key=False, activate=False):
        with self._lock:
            data = self._candidate(provider, base_url, model, api_key, clear_api_key, activate)
            name = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                                 prefix=".model-config-", delete=False) as handle:
                    name = handle.name
                    json.dump(data, handle, ensure_ascii=False, indent=2)
                os.chmod(name, 0o600)
                os.replace(name, self.path)
            except OSError:
                raise ModelError("模型配置保存失败，请检查后端配置目录的写入权限。") from None
            finally:
                if name and os.path.exists(name):
                    os.unlink(name)
            self._data = data
        return self.public()


class LLMClient:
    def __init__(self, config):
        self.config = dict(config)

    @property
    def local(self):
        return self.config["provider"] == "ollama"

    def _headers(self):
        return {"Authorization": f"Bearer {self.config['api_key']}"} if self.config["api_key"] else {}

    @staticmethod
    def _check(response):
        if response.status_code >= 300:
            hints = {401: "API Key 无效或已过期", 403: "没有访问权限", 404: "模型或接口路径不存在",
                     429: "请求限流或账户额度不足"}
            raise ModelError(f"模型服务返回 HTTP {response.status_code}："
                             + hints.get(response.status_code, "请检查服务商状态及模型配置"))

    def list_models(self):
        path = "/api/tags" if self.local else "/models"
        try:
            with httpx.Client(timeout=20, follow_redirects=False) as client:
                response = client.get(self.config["base_url"] + path, headers=self._headers())
                self._check(response)
                data = response.json()
            items = data.get("models", []) if self.local else data.get("data", [])
            return sorted({item["name" if self.local else "id"] for item in items
                           if isinstance(item, dict) and isinstance(item.get("name" if self.local else "id"), str)})
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
            raise ModelError("获取模型列表失败，请检查网络和 Base URL；也可手动输入模型 ID。") from None

    def _payload(self, messages, model, stream, options, tools):
        payload = {"model": model or self.config["model"], "messages": copy.deepcopy(messages), "stream": stream}
        if self.local:
            payload["options"] = options or {}
        # API services differ on sampling parameters; use their own defaults.
        if tools:
            payload["tools"] = tools
        if not self.local:
            for message in payload["messages"]:
                for call in message.get("tool_calls", []):
                    arguments = call["function"].get("arguments", {})
                    if not isinstance(arguments, str):
                        call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)
        return payload

    def chat(self, messages, model=None, options=None, tools=None, timeout=120):
        payload = self._payload(messages, model, False, options, tools)
        path = "/api/chat" if self.local else "/chat/completions"
        try:
            with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                response = client.post(self.config["base_url"] + path, headers=self._headers(), json=payload)
                self._check(response)
                data = response.json()
            if "error" in data:
                raise ModelError("模型服务返回错误，请检查模型及服务商配置。")
            return data["message"] if self.local else data["choices"][0]["message"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelError("模型调用失败，请检查网络、模型名称和接口兼容性。") from None

    def generate(self, prompt, options=None, timeout=60):
        if self.local:
            try:
                with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                    response = client.post(
                        self.config["base_url"] + "/api/generate", headers=self._headers(),
                        json={"model": self.config["model"], "prompt": prompt,
                              "stream": False, "options": options or {}},
                    )
                    self._check(response)
                    data = response.json()
                    if "error" in data:
                        raise ModelError("Ollama 生成失败，请检查模型是否已下载。")
                    return data["response"]
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
                raise ModelError("Ollama 生成失败，请检查服务连接和模型名称。") from None
        return self.chat([{"role": "user", "content": prompt}], options=options, timeout=timeout).get("content") or ""

    def stream(self, messages, model=None, options=None, timeout=120):
        payload = self._payload(messages, model, True, options, None)
        path = "/api/chat" if self.local else "/chat/completions"
        try:
            with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                with client.stream("POST", self.config["base_url"] + path,
                                   headers=self._headers(), json=payload) as response:
                    self._check(response)
                    for line in response.iter_lines():
                        if not line or line.startswith(":"):
                            continue
                        if not self.local:
                            if not line.startswith("data:"):
                                continue
                            line = line[5:].strip()
                            if line == "[DONE]":
                                break
                        data = json.loads(line)
                        if "error" in data:
                            raise ModelError("模型流式响应返回错误，请检查服务商配置。")
                        if self.local:
                            token = data.get("message", {}).get("content", "")
                        else:
                            choices = data.get("choices") or []
                            token = (choices[0].get("delta", {}).get("content") or "") if choices else ""
                        if token:
                            yield token
                        if self.local and data.get("done"):
                            break
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelError("模型流式调用失败，请检查网络和接口兼容性。") from None


model_config = ModelConfig()
_current_client = ContextVar("llm_client", default=None)


def get_llm():
    return _current_client.get() or LLMClient(model_config.snapshot())


@contextmanager
def use_llm(client):
    token = _current_client.set(client)
    try:
        yield client
    finally:
        _current_client.reset(token)


def iter_with_llm(client, iterable):
    """Bind each next() independently: Starlette may resume on another worker context."""
    iterator = iter(iterable)
    try:
        while True:
            with use_llm(client):
                try:
                    item = next(iterator)
                except StopIteration:
                    return
            yield item
    finally:
        with use_llm(client):
            close = getattr(iterator, "close", None)
            if close:
                close()
