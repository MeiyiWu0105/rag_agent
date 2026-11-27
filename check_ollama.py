import httpx

client = httpx.Client(timeout=5)
resp = client.get('http://localhost:11434/api/tags')
models = resp.json().get('models', [])

print('可用的Ollama模型:')
for m in models:
    print(f"  - {m['name']}")

# 检查embedding模型
embed_model = "shaw/dmeta-embedding-zh"
has_embed = any(m['name'] == embed_model for m in models)
print(f"\nEmbedding模型 '{embed_model}': {'✓ 已安装' if has_embed else '✗ 未安装'}")

if not has_embed:
    print(f"\n请运行: ollama pull {embed_model}")
