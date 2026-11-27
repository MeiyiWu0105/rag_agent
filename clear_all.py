"""清空所有文档和向量数据"""
from rag_engine import get_engine, CHROMA_PATH
import shutil
from pathlib import Path

print("正在清空所有数据...")

# 1. 删除ChromaDB目录
if Path(CHROMA_PATH).exists():
    shutil.rmtree(CHROMA_PATH)
    print(f"✓ 已删除 ChromaDB: {CHROMA_PATH}")

# 2. 删除元数据文件
meta_path = Path(CHROMA_PATH) / "doc_meta.json"
if meta_path.exists():
    meta_path.unlink()
    print(f"✓ 已删除元数据文件")

print("\n✅ 清空完成！")
print("请重新启动服务并重新上传文档。")
print("\n建议：")
print("1. 确保 Ollama 服务正常运行: ollama list")
print("2. 确保 Embedding 模型已下载: ollama pull shaw/dmeta-embedding-zh")
print("3. 重启服务: python main.py")
print("4. 重新上传文档（建议先上传1-2个测试）")
