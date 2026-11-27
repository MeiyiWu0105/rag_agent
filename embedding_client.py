"""Independent Ollama / OpenAI-compatible embeddings and vector-space identity."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading

import httpx
from langchain_core.embeddings import Embeddings

from llm_client import LLMClient, ModelConfig, ModelError, validate_url


EMBEDDING_PROVIDERS = {
    "ollama": {"label": "Ollama 本地向量模型", "base_url": os.getenv("OLLAMA_URL", "http://localhost:11434")},
    "openai": {"label": "OpenAI Embedding API", "base_url": "https://api.openai.com/v1", "default_model": "text-embedding-3-small"},
    "qwen": {"label": "通义千问 / 百炼 Embedding API", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "default_model": "text-embedding-v4"},
    "siliconflow": {"label": "硅基流动 Embedding API", "base_url": "https://api.siliconflow.cn/v1", "default_model": "BAAI/bge-m3"},
    "custom": {"label": "自定义 OpenAI 兼容 Embedding API", "base_url": ""},
}


class EmbeddingError(ModelError):
    pass


embedding_config = ModelConfig(
    path=os.getenv("EMBEDDING_CONFIG_PATH", str(Path(__file__).parent / "embedding_config.json")),
    providers=EMBEDDING_PROVIDERS, separate_active=True,
    default_model=os.getenv("EMBED_MODEL", "shaw/dmeta-embedding-zh"),
)


def identity(config):
    # Credentials do not define geometry and must never appear in directory names.
    return {key: config[key] for key in ("provider", "base_url", "model")}


def fingerprint(config):
    raw = json.dumps(identity(config), sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def space_path(config, base, legacy_model=None, legacy_url=None):
    base = Path(base)
    marker = base / "embedding_space.json"
    use_legacy = (config["provider"] == "ollama" and config["model"] == legacy_model
                  and config["base_url"].rstrip("/") == (legacy_url or "").rstrip("/"))
    if use_legacy and marker.exists():
        use_legacy = read_manifest(base).get("identity") == identity(config)
    return base if use_legacy else base / "embedding_spaces" / fingerprint(config)


def read_manifest(folder):
    path = Path(folder) / "embedding_space.json"
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError()
        return value
    except (OSError, ValueError):
        raise EmbeddingError("知识库向量模型记录无法读取，请检查 embedding_space.json。") from None


def write_manifest(folder, config, dimensions=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = {"identity": identity(config), "space_id": fingerprint(config)}
    if dimensions is not None:
        data["dimensions"] = dimensions
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, prefix=".embedding-", delete=False) as handle:
            temporary = handle.name
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, folder / "embedding_space.json")
    except OSError:
        raise EmbeddingError("无法保存向量模型记录，请检查知识库目录写入权限。") from None
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


class ConfiguredEmbeddings(Embeddings):
    def __init__(self, config, folder=None, batch_size=8):
        self._config = dict(config)
        self._lock = threading.RLock()
        self._folder = Path(folder) if folder is not None else None
        self._batch_size = max(1, min(int(batch_size), 8))
        self._dimensions = None
        self._local = None
        self._http = None
        if self._folder is not None:
            manifest = read_manifest(self._folder)
            if manifest and manifest.get("identity") != identity(config):
                raise EmbeddingError("当前向量模型与知识库不匹配，请切换到正确的知识库。")
            self._dimensions = manifest.get("dimensions")
        if config["provider"] == "ollama":
            from langchain_ollama import OllamaEmbeddings
            self._local = OllamaEmbeddings(model=config["model"], base_url=config["base_url"])

    def update_credentials(self, config):
        with self._lock:
            if identity(config) != identity(self._config):
                raise EmbeddingError("不能在现有知识库中替换向量模型。")
            self._config["api_key"] = config.get("api_key", "")

    def close(self):
        with self._lock:
            if self._http is not None:
                self._http.close()
                self._http = None

    def _validate_vectors(self, vectors, count):
        if not isinstance(vectors, list) or len(vectors) != count:
            raise EmbeddingError("Embedding API 返回的向量数量与文本数量不一致。")
        dimensions = None
        converted = []
        for vector in vectors:
            if not isinstance(vector, list) or not vector:
                raise EmbeddingError("Embedding API 没有返回有效的浮点向量，请检查是否选中了向量模型。")
            try:
                invalid = any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in vector)
            except (OverflowError, TypeError, ValueError):
                invalid = True
            if invalid:
                raise EmbeddingError("Embedding API 返回了无效向量数值。")
            if not any(vector):
                raise EmbeddingError("Embedding API 返回了全零向量。")
            if dimensions is None:
                dimensions = len(vector)
            if len(vector) != dimensions:
                raise EmbeddingError("Embedding API 返回的向量维度不一致。")
            converted.append([float(v) for v in vector])
        if not converted:
            return []
        with self._lock:
            if self._dimensions is not None and dimensions != self._dimensions:
                raise EmbeddingError("向量维度与该知识库原有记录不一致；请使用正确模型或创建新的知识库后重新上传。")
            if self._dimensions is None:
                if self._folder is not None:
                    write_manifest(self._folder, self._config, dimensions)
                self._dimensions = dimensions
        return converted

    @property
    def dimensions(self):
        return self._dimensions

    def _api_embed(self, texts):
        with self._lock:
            config = dict(self._config)
        if not config.get("api_key"):
            raise EmbeddingError("请在“文档向量模型”中保存 Embedding API Key。")
        endpoint = validate_url(config["base_url"]) + "/embeddings"
        try:
            # HTTPX clients support concurrent requests. Reuse the pool for upload
            # batches and queries, but pass the current key per request.
            with self._lock:
                if self._http is None:
                    self._http = httpx.Client(timeout=45, follow_redirects=False)
                client = self._http
            response = client.post(endpoint, headers={"Authorization": "Bearer " + config["api_key"]},
                                   json={"model": config["model"], "input": texts, "encoding_format": "float"})
            LLMClient._check(response)
            payload = response.json()
            if not isinstance(payload, dict) or "error" in payload:
                raise EmbeddingError("Embedding API 返回错误，请检查向量模型名称及平台权限。")
            data = payload.get("data")
            if not isinstance(data, list) or len(data) != len(texts):
                raise EmbeddingError("Embedding API 响应不兼容，缺少正确的 data 向量列表。")
            ordered = [None] * len(texts)
            for item in data:
                index = item.get("index") if isinstance(item, dict) else None
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(texts) or ordered[index] is not None:
                    raise EmbeddingError("Embedding API 返回了无效或重复的向量 index。")
                ordered[index] = item.get("embedding")
            return self._validate_vectors(ordered, len(texts))
        except ModelError as exc:
            raise EmbeddingError(str(exc)) from None
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
            raise EmbeddingError("Embedding API 调用失败，请检查网络、Base URL 和向量接口兼容性。") from None

    def embed_documents(self, texts):
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError("待向量化的文本不能为空。")
        if self._local is not None:
            return self._validate_vectors(self._local.embed_documents(texts), len(texts))
        vectors = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._api_embed(texts[start:start + self._batch_size]))
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def list_embedding_models(config):
    models = LLMClient(config).list_models()
    markers = ("embed", "bge", "gte", "e5-", "m3e", "dmeta", "jina")
    return [model for model in models if any(word in model.lower() for word in markers)]
