"""
Enterprise RAG Engine  v2  [Windows/GPU Edition]
LangChain + ChromaDB + Ollama
优化：混合检索(BM25+向量+RRF)、上下文窗口扩展、文档摘要、查询改写
支持: PDF, DOCX, PPTX, TXT, MD, CSV
"""
import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch

from llm_client import get_llm
from langchain_chroma import Chroma
from langchain_core.documents import Document
from embedding_client import (ConfiguredEmbeddings, EmbeddingError, embedding_config,
                              fingerprint, space_path, read_manifest, write_manifest)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

# ─── 配置 ─────────────────────────────────────────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL",    "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL",   "shaw/dmeta-embedding-zh")
# EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "128"))
LLM_MODEL = os.getenv("LLM_MODEL",     "qwen2.5:7b")
CHROMA_PATH   = os.getenv("CHROMA_PATH",   str(Path(__file__).parent / "chroma_db"))
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE",     "500"))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP",  "80"))
TOP_K          = int(os.getenv("TOP_K",          "6"))
NUM_CTX        = int(os.getenv("NUM_CTX",        "8192"))
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"
RERANK_MODEL   = os.getenv("RERANK_MODEL",   "BAAI/bge-reranker-v2-m3")
RERANK_FACTOR  = int(os.getenv("RERANK_FACTOR",  "4"))

# ── 检索优化参数 ───────────────────────────────────────────────────────────────
CONTEXT_WINDOW    = int(os.getenv("CONTEXT_WINDOW",    "2"))
HYBRID_SEARCH     = os.getenv("HYBRID_SEARCH",  "true").lower() == "true"
RRF_K             = int(os.getenv("RRF_K",             "60"))
QUERY_REWRITE     = os.getenv("QUERY_REWRITE",  "true").lower() == "true"
SUMMARY_ENABLED   = os.getenv("SUMMARY_ENABLED","true").lower() == "true"
SUMMARY_MAX_CHARS = int(os.getenv("SUMMARY_MAX_CHARS", "3000"))

# ── Embedding批次大小（避免超过Ollama模型的max_batch限制）──────────────────────
EMBED_BATCH_SIZE  = int(os.getenv("EMBED_BATCH_SIZE", "50"))

# ── OCR 开关 ───────────────────────────────────────────────────────────────────
OCR_ENABLED  = os.getenv("OCR_ENABLED",  "false").lower() == "true"
OCR_TIMEOUT  = int(os.getenv("OCR_TIMEOUT", "120"))

# ── 扫描版PDF检测阈值（每页最少字符数）────────────────────────────────────────
_SCANNED_CHARS_PER_PAGE = int(os.getenv("SCANNED_CHARS_THRESHOLD", "30"))

# ── Windows 专用路径配置（可通过环境变量覆盖）─────────────────────────────────
# Tesseract 安装路径：https://github.com/UB-Mannheim/tesseract/wiki
_WIN_TESSERACT = os.getenv(
    "TESSERACT_PATH",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)
# Poppler 安装路径（解压后的 bin 目录）：https://github.com/oschwartz10612/poppler-windows
_WIN_POPPLER = os.getenv(
    "POPPLER_PATH",
    r"C:\poppler\poppler-25.12.0\Library\bin",
)

COLLECTION_NAME = "rag_docs"

# ─── 设备检测（Windows：优先 CUDA，无 GPU 则 CPU）────────────────────────────
def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

DEVICE = _get_device()
print(f"[Device] 使用设备: {DEVICE}")
if DEVICE == "cuda":
    print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")

# ─── 文档解析：各格式多策略实现 ────────────────────────────────────────────────

def _check_pdf_encrypted(path: str) -> None:
    from pypdf import PdfReader
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError(
                "PDF 已加密/有密码保护。请在 Adobe Acrobat 或 PDF 工具中移除密码后重新上传。"
            )
    except ValueError:
        raise
    except Exception:
        pass


def _is_scanned_pdf(text: str, page_count: int) -> bool:
    if not text or not text.strip():
        return True
    effective = len(text.strip())
    return (effective / max(page_count, 1)) < _SCANNED_CHARS_PER_PAGE


def _pdf_page_count(path: str) -> int:
    try:
        from pypdf import PdfReader
        return len(PdfReader(path).pages)
    except Exception:
        return 1


def _get_poppler_path() -> Optional[str]:
    """返回 Windows 下 poppler bin 目录，不存在则返回 None（Linux/Mac 无需指定）。"""
    if sys.platform != "win32":
        return None
    p = Path(_WIN_POPPLER)
    return str(p) if p.exists() else None


def _parse_pdf_pypdf(path: str) -> str:
    from pypdf import PdfReader
    _check_pdf_encrypted(path)
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text and text.strip():
            pages.append(text.strip())
    result = "\n\n".join(pages)
    if _is_scanned_pdf(result, len(reader.pages)):
        return ""
    return result


def _parse_pdf_miner(path: str) -> str:
    _check_pdf_encrypted(path)
    from pdfminer.high_level import extract_text
    text = extract_text(path) or ""
    if _is_scanned_pdf(text, _pdf_page_count(path)):
        return ""
    return text


def _parse_pdf_lenient(path: str) -> str:
    from pypdf import PdfReader
    _check_pdf_encrypted(path)
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text()
            if text and text.strip():
                pages.append(text.strip())
        except Exception:
            continue
    result = "\n\n".join(pages)
    if _is_scanned_pdf(result, len(reader.pages)):
        return ""
    return result


def _parse_pdf_ocr_tesseract(path: str) -> str:
    # 逐页渲染：每次只加载 1 页，处理完立即释放，避免 OOM
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        raise ValueError("pytesseract/pdf2image 未安装，运行: pip install pytesseract pdf2image")

    # Windows 下指定 tesseract 可执行文件路径
    if sys.platform == "win32":
        tess_path = Path(_WIN_TESSERACT)
        if tess_path.exists():
            pytesseract.pytesseract.tesseract_cmd = str(tess_path)
        else:
            raise ValueError(
                f"Tesseract 未找到：{_WIN_TESSERACT}\n"
                "请从 https://github.com/UB-Mannheim/tesseract/wiki 安装，"
                "或设置环境变量 TESSERACT_PATH"
            )

    try:
        available = pytesseract.get_languages()
        lang = "+".join(l for l in ["chi_sim", "chi_tra", "eng"] if l in available)
        if not lang:
            lang = "eng"
    except Exception:
        lang = "chi_sim+eng"

    poppler_path = _get_poppler_path()
    page_count = _pdf_page_count(path)
    texts = []
    for i in range(1, page_count + 1):
        try:
            kwargs: Dict[str, Any] = dict(dpi=200, first_page=i, last_page=i)
            if poppler_path:
                kwargs["poppler_path"] = poppler_path
            imgs = convert_from_path(path, **kwargs)
            if not imgs:
                continue
            img = imgs[0]
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(
                    pytesseract.image_to_string, img, lang=lang, config="--psm 6"
                )
                try:
                    text = fut.result(timeout=OCR_TIMEOUT)
                except concurrent.futures.TimeoutError:
                    print(f"[OCR-tesseract] 第{i}页超时（{OCR_TIMEOUT}s），已跳过")
                    continue
            if text.strip():
                texts.append(text.strip())
        except Exception as e:
            print(f"[OCR-tesseract] 第{i}页失败: {e}")
            continue
    if not texts:
        raise ValueError("tesseract OCR 未识别到任何文字")
    return "\n\n".join(texts)


def _parse_pdf_ocr_easyocr(path: str) -> str:
    try:
        import easyocr
        import numpy as np
        from pdf2image import convert_from_path
    except ImportError:
        raise ValueError("easyocr 未安装，运行: pip install easyocr")
    print("[OCR-easyocr] 首次运行需下载模型，请稍候…")
    reader = easyocr.Reader(["ch_sim", "en"], gpu=(DEVICE == "cuda"), verbose=False)
    poppler_path = _get_poppler_path()
    page_count = _pdf_page_count(path)
    texts = []
    for i in range(1, page_count + 1):
        try:
            kwargs: Dict[str, Any] = dict(dpi=200, first_page=i, last_page=i)
            if poppler_path:
                kwargs["poppler_path"] = poppler_path
            imgs = convert_from_path(path, **kwargs)
            if not imgs:
                continue
            results = reader.readtext(np.array(imgs[0]))
            page_text = "\n".join(item[1] for item in results if item[2] > 0.3)
            if page_text.strip():
                texts.append(page_text.strip())
        except Exception as e:
            print(f"[OCR-easyocr] 第{i}页失败: {e}")
            continue
    if not texts:
        raise ValueError("easyocr OCR 未识别到任何文字")
    return "\n\n".join(texts)


def _parse_docx_full(path: str) -> str:
    from docx import Document as DocxDoc
    doc = DocxDoc(path)
    parts = []
    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            parts.append(t)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                parts.append(row_text)
    return "\n\n".join(parts)


def _parse_docx_no_tables(path: str) -> str:
    from docx import Document as DocxDoc
    doc = DocxDoc(path)
    return "\n\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())


def _parse_docx_xml(path: str) -> str:
    import re, zipfile
    with zipfile.ZipFile(path, "r") as z:
        with z.open("word/document.xml") as f:
            xml = f.read().decode("utf-8", errors="replace")
    text = re.sub(r"<[^>]+>", " ", xml)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_doc_legacy(path: str) -> str:
    """Windows: LibreOffice 转换 .doc → .docx"""
    import subprocess
    # Windows 常见安装路径
    soffice_candidates = [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "soffice",
    ]
    for soffice in soffice_candidates:
        try:
            subprocess.run([soffice, "--version"], capture_output=True, timeout=5,
                           creationflags=0x08000000)  # CREATE_NO_WINDOW
            with tempfile.TemporaryDirectory() as tmpdir:
                ret = subprocess.run(
                    [soffice, "--headless", "--convert-to", "docx",
                     "--outdir", tmpdir, path],
                    capture_output=True, timeout=120,
                    creationflags=0x08000000,
                )
                if ret.returncode == 0:
                    converted = list(Path(tmpdir).glob("*.docx"))
                    if converted:
                        return _parse_docx_full(str(converted[0]))
            break
        except FileNotFoundError:
            continue
        except Exception:
            continue
    raise ValueError(
        "LibreOffice 不可用或转换失败。\n"
        "请安装 LibreOffice: https://www.libreoffice.org/download/download-libreoffice/"
    )


def _parse_doc_olefile(path: str) -> str:
    """olefile 直接读 OLE2 二进制流"""
    try:
        import olefile
    except ImportError:
        raise ValueError("olefile 未安装，运行: pip install olefile")
    import re
    if not olefile.isOleFile(path):
        raise ValueError("文件不是有效的 OLE2 格式")
    ole = olefile.OleFileIO(path)
    try:
        best = ""
        for stream in ole.listdir():
            stream_name = "/".join(stream)
            try:
                data = ole.openstream(stream_name).read()
                if len(data) < 20:
                    continue
                candidate = data.decode("utf-16-le", errors="ignore")
                candidate = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", candidate)
                candidate = re.sub(r" {2,}", " ", candidate).strip()
                if len(candidate) > len(best):
                    best = candidate
            except Exception:
                continue
        if len(best) > 50:
            return best
        raise ValueError("olefile 未提取到有效文本")
    finally:
        ole.close()


def _parse_doc_binary(path: str) -> str:
    """二进制扫描兜底"""
    import re
    with open(path, "rb") as f:
        data = f.read()
    try:
        text_u16 = data.decode("utf-16-le", errors="ignore")
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text_u16)
        clean = re.sub(r"[^\S\n]+", " ", clean)
        lines = [l.strip() for l in clean.splitlines() if len(l.strip()) > 4]
        result = "\n".join(lines)
        if len(result) > 100:
            return result
    except Exception:
        pass
    chunks = re.findall(rb"[\x20-\x7e\t]{5,}", data)
    result = "\n".join(c.decode("ascii", errors="ignore") for c in chunks)
    if len(result) > 100:
        return result
    raise ValueError("二进制扫描未找到有效文本，文件可能损坏或为扫描件")


def _parse_pptx_full(path: str) -> str:
    from pptx import Presentation
    prs = Presentation(path)
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            for para in shape.text_frame.paragraphs:
                line = "".join(run.text for run in para.runs).strip()
                if line:
                    texts.append(line)
        if texts:
            slides.append(f"[第{i}页]\n" + "\n".join(texts))
    return "\n\n".join(slides)


def _parse_pptx_safe(path: str) -> str:
    from pptx import Presentation
    prs = Presentation(path)
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        try:
            for shape in slide.shapes:
                try:
                    if not shape.has_text_frame:
                        continue
                    for para in shape.text_frame.paragraphs:
                        try:
                            line = "".join(run.text for run in para.runs).strip()
                            if line:
                                texts.append(line)
                        except Exception:
                            continue
                except Exception:
                    continue
        except Exception:
            continue
        if texts:
            slides.append(f"[第{i}页]\n" + "\n".join(texts))
    return "\n\n".join(slides)


_TEXT_ENCODINGS = ["utf-8-sig", "utf-8", "gbk", "gb2312", "utf-16", "big5", "latin-1"]


def _parse_text_multienc(path: str) -> str:
    for enc in _TEXT_ENCODINGS:
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _parse_csv_smart(path: str) -> str:
    import csv
    for enc in _TEXT_ENCODINGS:
        try:
            with open(path, encoding=enc, newline="") as f:
                raw_text = f.read()
            sample = raw_text[:4096]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel
            rows = list(csv.reader(raw_text.splitlines(), dialect=dialect))
            if not rows:
                return raw_text
            lines = [" | ".join(cell.strip() for cell in row) for row in rows if any(c.strip() for c in row)]
            return "\n".join(lines)
        except (UnicodeDecodeError, LookupError):
            continue
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _parse_xlsx(path: str) -> str:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    parts: List[str] = []
    for sheet in wb.worksheets:
        parts.append(f"[工作表: {sheet.title}]")
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None and str(c).strip()]
            if cells:
                parts.append(" | ".join(cells))
    wb.close()
    return "\n".join(parts)


def _parse_xls(path: str) -> str:
    import xlrd
    wb = xlrd.open_workbook(path)
    parts: List[str] = []
    for sheet in wb.sheets():
        parts.append(f"[工作表: {sheet.name}]")
        for row_idx in range(sheet.nrows):
            cells = [
                str(sheet.cell(row_idx, col_idx).value)
                for col_idx in range(sheet.ncols)
                if str(sheet.cell(row_idx, col_idx).value).strip()
            ]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _parse_xlsx_as_csv(path: str) -> str:
    return _parse_xls(path)


def _parse_html(path: str) -> str:
    import re
    raw = _parse_text_multienc(path)
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "head", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
    except ImportError:
        text = re.sub(r"<script[^>]*>[\s\S]*?</script>", " ", raw, flags=re.I)
        text = re.sub(r"<style[^>]*>[\s\S]*?</style>",  " ", text, flags=re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"&[a-zA-Z]+;", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _parse_json(path: str) -> str:
    import json as _json
    raw = _parse_text_multienc(path)
    try:
        data = _json.loads(raw)
        return _json.dumps(data, ensure_ascii=False, indent=2)
    except _json.JSONDecodeError:
        return raw


def _parse_xml(path: str) -> str:
    import re
    raw = _parse_text_multienc(path)
    try:
        import xml.etree.ElementTree as ET
        root = ET.fromstring(raw.encode("utf-8", errors="replace"))
        parts: List[str] = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                parts.append(elem.text.strip())
            if elem.tail and elem.tail.strip():
                parts.append(elem.tail.strip())
        return "\n".join(parts)
    except Exception:
        text = re.sub(r"<[^>]+>", " ", raw)
        return re.sub(r"\s+", " ", text).strip()


def _parse_rtf(path: str) -> str:
    raw = _parse_text_multienc(path)
    try:
        from striprtf.striprtf import rtf_to_text
        return rtf_to_text(raw).strip()
    except ImportError:
        import re
        text = re.sub(r"\{[^{}]*\}", " ", raw)
        text = re.sub(r"\\[a-z]+\-?\d*\s?", " ", text)
        text = re.sub(r"[{}\\]", " ", text)
        return re.sub(r"\s+", " ", text).strip()


def _parse_eml(path: str) -> str:
    import email as _email
    import re
    raw = _parse_text_multienc(path)
    msg = _email.message_from_string(raw)
    parts: List[str] = []
    for header in ("From", "To", "CC", "Subject", "Date"):
        val = msg.get(header)
        if val:
            parts.append(f"{header}: {val}")
    if parts:
        parts.append("")

    def _extract_body(m) -> None:
        if m.is_multipart():
            for part in m.walk():
                _extract_body(part)
        else:
            ct = m.get_content_type()
            payload = m.get_payload(decode=True)
            if not payload:
                return
            charset = m.get_content_charset() or "utf-8"
            text = payload.decode(charset, errors="replace")
            if ct == "text/plain":
                parts.append(text)
            elif ct == "text/html":
                try:
                    from bs4 import BeautifulSoup
                    parts.append(BeautifulSoup(text, "html.parser").get_text("\n"))
                except ImportError:
                    parts.append(re.sub(r"<[^>]+>", " ", text))

    _extract_body(msg)
    return "\n".join(parts)


# ─── PDF 解析策略 ─────────────────────────────────────────────────────────────
_BASE_PDF_STRATEGIES: List[Tuple[str, Callable[[str], str]]] = [
    ("pypdf",         _parse_pdf_pypdf),
    ("pdfminer",      _parse_pdf_miner),
    ("pypdf-lenient", _parse_pdf_lenient),
]
_OCR_PDF_STRATEGIES: List[Tuple[str, Callable[[str], str]]] = [
    ("ocr-tesseract", _parse_pdf_ocr_tesseract),
    ("ocr-easyocr",   _parse_pdf_ocr_easyocr),
]
_pdf_strategies = _BASE_PDF_STRATEGIES + (_OCR_PDF_STRATEGIES if OCR_ENABLED else [])

_STRATEGIES: Dict[str, List[Tuple[str, Callable[[str], str]]]] = {
    ".pdf":      _pdf_strategies,
    ".docx":     [("python-docx",      _parse_docx_full),
                  ("docx-no-tables",   _parse_docx_no_tables),
                  ("docx-xml",         _parse_docx_xml)],
    # Windows: textutil/antiword/catdoc 不可用，改用 LibreOffice → olefile → 二进制
    ".doc":      [("libreoffice",      _parse_doc_legacy),
                  ("olefile",          _parse_doc_olefile),
                  ("binary-extract",   _parse_doc_binary)],
    ".rtf":      [("striprtf",         _parse_rtf)],
    ".pptx":     [("python-pptx",      _parse_pptx_full),
                  ("pptx-safe",        _parse_pptx_safe)],
    ".ppt":      [("python-pptx",      _parse_pptx_full),
                  ("pptx-safe",        _parse_pptx_safe),
                  ("binary-extract",   _parse_doc_binary)],
    ".xlsx":     [("openpyxl",         _parse_xlsx),
                  ("xlrd-fallback",    _parse_xlsx_as_csv)],
    ".xls":      [("xlrd",             _parse_xls),
                  ("openpyxl-fallback",_parse_xlsx)],
    ".csv":      [("csv-smart",        _parse_csv_smart),
                  ("multienc",         _parse_text_multienc)],
    ".txt":      [("multienc",         _parse_text_multienc)],
    ".md":       [("multienc",         _parse_text_multienc)],
    ".markdown": [("multienc",         _parse_text_multienc)],
    ".html":     [("beautifulsoup",    _parse_html)],
    ".htm":      [("beautifulsoup",    _parse_html)],
    ".json":     [("json",             _parse_json)],
    ".xml":      [("xml-etree",        _parse_xml)],
    ".eml":      [("email",            _parse_eml)],
}

SUPPORTED_EXTENSIONS = set(_STRATEGIES.keys())


def parse_document(file_path: str, filename: str,
                   ocr_enabled: Optional[bool] = None) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        use_ocr = ocr_enabled if ocr_enabled is not None else OCR_ENABLED
        strategies = _BASE_PDF_STRATEGIES + (_OCR_PDF_STRATEGIES if use_ocr else [])
    else:
        strategies = _STRATEGIES.get(ext)
    if not strategies:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"不支持的文件类型: {ext}，支持格式: {supported}")
    attempt_errors: List[str] = []
    for strategy_name, fn in strategies:
        try:
            text = fn(file_path)
            if text and text.strip():
                if attempt_errors:
                    print(f"[Parser] {filename}: 策略 '{strategy_name}' 成功"
                          f"（跳过 {len(attempt_errors)} 个失败策略）")
                return text
            attempt_errors.append(f"{strategy_name}: 提取内容为空")
        except Exception as e:
            attempt_errors.append(f"{strategy_name}: {e}")
    raise ValueError(
        f"所有解析策略均失败（共 {len(attempt_errors)} 个）：\n"
        + "\n".join(f"  · {e}" for e in attempt_errors)
    )


# ─── 线程超时工具 ──────────────────────────────────────────────────────────────

def _run_with_timeout(func: Callable, args: tuple = (), timeout_sec: float = 120,
                      desc: str = "操作") -> Any:
    result_holder: List[Any] = [None]
    exc_holder:    List[Optional[Exception]] = [None]
    done = threading.Event()

    def _worker() -> None:
        try:
            result_holder[0] = func(*args)
        except Exception as exc:
            exc_holder[0] = exc
        finally:
            done.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    if not done.wait(timeout=timeout_sec):
        raise TimeoutError(
            f"{desc} 超时（>{timeout_sec:.0f}s），请检查 Ollama 服务是否正常运行，"
            "或尝试减小文件大小后重新上传。"
        )
    if exc_holder[0] is not None:
        raise exc_holder[0]
    return result_holder[0]


# ─── RAG 引擎 ──────────────────────────────────────────────────────────────────

class RAGEngine:

    def __init__(self, embedding_settings=None, storage_path=None) -> None:
        config = embedding_settings or embedding_config.snapshot(require_key=False)
        storage = Path(storage_path) if storage_path is not None else space_path(config, CHROMA_PATH, EMBED_MODEL, OLLAMA_URL)
        manifest = read_manifest(storage)
        self.embeddings = ConfiguredEmbeddings(config, storage)
        if not manifest:
            write_manifest(storage, config)
        self.embedding_space_id = fingerprint(config)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ";", " ", ""],
        )
        storage.mkdir(parents=True, exist_ok=True)
        self._chroma = chromadb.PersistentClient(path=str(storage))
        self.store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(storage),
            embedding_function=self.embeddings,
        )
        self._meta_path = storage / "doc_meta.json"
        self._meta: Dict[str, Dict[str, Any]] = self._load_meta()
        self._reranker = self._init_reranker()

        self._meta_lock = threading.Lock()
        self._summary_sem = threading.Semaphore(2)

        self._bm25 = None
        self._bm25_ids: List[str] = []
        self._bm25_texts: List[str] = []
        self._bm25_metadatas: List[Dict] = []
        self._bm25_id_to_idx: Dict[str, int] = {}
        self._bm25_dirty = True
        self._bm25_building = False
        self._bm25_lock = threading.Lock()

        self._bm25_rebuild_timer: Optional[threading.Timer] = None
        self._bm25_debounce_sec = 3.0

        self._trigger_bm25_rebuild()

    def _init_reranker(self):
        if not RERANK_ENABLED:
            return None
        try:
            from FlagEmbedding import FlagReranker
            print(f"[Reranker] 加载模型: {RERANK_MODEL}")
            return FlagReranker(RERANK_MODEL, use_fp16=True, device=DEVICE)
        except ImportError:
            print("[Reranker] FlagEmbedding 未安装，已跳过重排序。运行: pip install FlagEmbedding")
            return None
        except Exception as e:
            print(f"[Reranker] 加载失败: {e}，已跳过重排序")
            return None

    def _load_meta(self) -> Dict[str, Dict[str, Any]]:
        if self._meta_path.exists():
            try:
                with open(self._meta_path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_meta(self) -> None:
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(self._meta, f, ensure_ascii=False, indent=2)

    def _tokenize(self, text: str) -> List[str]:
        try:
            import jieba
            return list(jieba.cut(text))
        except ImportError:
            return list(text.lower())

    def _trigger_bm25_rebuild(self) -> None:
        if not HYBRID_SEARCH:
            return
        with self._bm25_lock:
            if self._bm25_rebuild_timer is not None:
                self._bm25_rebuild_timer.cancel()
            t = threading.Timer(self._bm25_debounce_sec, self._debounced_rebuild)
            t.daemon = True
            self._bm25_rebuild_timer = t
            t.start()

    def _debounced_rebuild(self) -> None:
        with self._bm25_lock:
            if self._bm25_building:
                self._bm25_dirty = True
                return
            self._bm25_building = True
        try:
            self._rebuild_bm25()
            with self._bm25_lock:
                self._bm25_dirty = False
        except Exception as e:
            print(f"[BM25] 重建失败: {e}")
        finally:
            with self._bm25_lock:
                self._bm25_building = False

    def _rebuild_bm25(self) -> None:
        if not HYBRID_SEARCH:
            self._bm25 = None
            return
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            print("[BM25] rank_bm25 未安装，已跳过。运行: pip install rank_bm25")
            self._bm25 = None
            return

        col = self._chroma.get_or_create_collection(COLLECTION_NAME)
        total = col.count()
        if total == 0:
            with self._bm25_lock:
                self._bm25 = None
                self._bm25_ids = []
                self._bm25_texts = []
                self._bm25_metadatas = []
                self._bm25_id_to_idx = {}
            return

        print(f"[BM25] 构建索引（{total} 个块）…")

        _BM25_FETCH_BATCH = 2000
        all_ids: List[str] = []
        all_texts: List[str] = []
        all_metadatas: List[Dict] = []

        offset = 0
        while True:
            result = col.get(
                include=["documents", "metadatas"],
                limit=_BM25_FETCH_BATCH,
                offset=offset,
            )
            batch_ids = result["ids"]
            if not batch_ids:
                break
            all_ids.extend(batch_ids)
            all_texts.extend(result["documents"])
            all_metadatas.extend(result["metadatas"])
            offset += len(batch_ids)
            if len(batch_ids) < _BM25_FETCH_BATCH:
                break

        corpus = [self._tokenize(t) for t in all_texts]
        bm25   = BM25Okapi(corpus)

        with self._bm25_lock:
            self._bm25_ids       = all_ids
            self._bm25_texts     = all_texts
            self._bm25_metadatas = all_metadatas
            self._bm25_id_to_idx = {cid: i for i, cid in enumerate(all_ids)}
            self._bm25           = bm25
        print(f"[BM25] 索引就绪，共 {len(all_ids)} 个块")

    def _ensure_bm25(self) -> None:
        with self._bm25_lock:
            dirty    = self._bm25_dirty
            building = self._bm25_building
        if dirty and not building:
            self._trigger_bm25_rebuild()

    def _bm25_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        with self._bm25_lock:
            bm25 = self._bm25
            ids = self._bm25_ids
            texts = self._bm25_texts
            metadatas = self._bm25_metadatas
        if bm25 is None or not ids:
            return []
        tokens = self._tokenize(query)
        scores = bm25.get_scores(tokens)
        top_indices = scores.argsort()[::-1][:k * 2]
        with self._meta_lock:
            live_documents = set(self._meta)
        valid = [i for i in top_indices if scores[i] > 0
                 and metadatas[i].get("doc_id") in live_documents][:k]
        if not valid:
            return []
        results = []
        for i in valid:
            meta = metadatas[i]
            results.append({
                "chroma_id":    ids[i],
                "content":      texts[i],
                "filename":     meta.get("filename", "未知"),
                "doc_id":       meta.get("doc_id", ""),
                "chunk_index":  meta.get("chunk_index", 0),
                "total_chunks": meta.get("total_chunks", 1),
                "score":        float(scores[i]),
                "source":       "bm25",
            })
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def _vector_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        col = self._chroma.get_or_create_collection(COLLECTION_NAME)
        total = col.count()
        if total == 0:
            return []
        try:
            embedding = self.embeddings.embed_query(query)
        except EmbeddingError:
            raise
        except Exception as e:
            print(f"[VectorSearch] 向量化失败: {e}")
            return []
        n = min(k, total)
        result = col.query(
            query_embeddings=[embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        items = []
        for cid, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0]
        ):
            score = max(0.0, 1.0 - dist / 2.0)
            items.append({
                "chroma_id":    cid,
                "content":      doc,
                "filename":     meta.get("filename", "未知"),
                "doc_id":       meta.get("doc_id", ""),
                "chunk_index":  meta.get("chunk_index", 0),
                "total_chunks": meta.get("total_chunks", 1),
                "score":        round(score, 4),
                "source":       "vector",
            })
        return items

    def _rrf_merge(self, ranked_lists: List[List[Dict[str, Any]]], k: int = RRF_K) -> List[Dict[str, Any]]:
        rrf_scores: Dict[str, float] = {}
        meta_map: Dict[str, Dict[str, Any]] = {}
        for ranked in ranked_lists:
            for rank, item in enumerate(ranked, 1):
                cid = item["chroma_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)
                if cid not in meta_map:
                    meta_map[cid] = item
        merged = []
        for cid, rrf_score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            item = meta_map[cid].copy()
            item["score"] = round(rrf_score, 5)
            merged.append(item)
        return merged

    def _rewrite_query(self, query: str) -> List[str]:
        prompt = (
            "请将以下检索查询改写为2个语义相似但措辞不同的查询，用于知识库检索。\n"
            "要求：只输出查询列表，每行一条，不要编号，不要任何其他内容。\n\n"
            f"原始查询：{query}"
        )
        try:
            result = get_llm().generate(
                prompt, options={"num_ctx": 512, "temperature": 0.3}, timeout=15
            ).strip()
            variants = [line.strip() for line in result.split("\n")
                        if line.strip() and line.strip() != query][:2]
            if variants:
                return [query] + variants
        except Exception as e:
            print(f"[QueryRewrite] 失败（不影响检索）: {e}")
        return [query]

    def _expand_contexts_batch(self, candidates: List[Dict[str, Any]]) -> Dict[str, str]:
        if CONTEXT_WINDOW == 0:
            return {}
        doc_ranges: Dict[str, Tuple[int, int]] = {}
        cid_to_range: Dict[str, Tuple[str, int, int]] = {}
        for c in candidates:
            doc_id      = c["doc_id"]
            chunk_index = c["chunk_index"]
            total       = c["total_chunks"]
            start = max(0, chunk_index - CONTEXT_WINDOW)
            end   = min(total - 1, chunk_index + CONTEXT_WINDOW)
            cid_to_range[c["chroma_id"]] = (doc_id, start, end)
            if doc_id in doc_ranges:
                prev_s, prev_e = doc_ranges[doc_id]
                doc_ranges[doc_id] = (min(prev_s, start), max(prev_e, end))
            else:
                doc_ranges[doc_id] = (start, end)
        if not doc_ranges:
            return {}
        col = self._chroma.get_or_create_collection(COLLECTION_NAME)
        doc_chunks: Dict[str, Dict[int, str]] = {}
        for doc_id, (min_s, max_e) in doc_ranges.items():
            try:
                result = col.get(
                    where={
                        "$and": [
                            {"doc_id":      {"$eq":  doc_id}},
                            {"chunk_index": {"$gte": min_s}},
                            {"chunk_index": {"$lte": max_e}},
                        ]
                    },
                    include=["documents", "metadatas"],
                )
                doc_chunks[doc_id] = {
                    meta.get("chunk_index", 0): text
                    for text, meta in zip(result["documents"], result["metadatas"])
                }
            except Exception as e:
                print(f"[ContextExpand] doc {doc_id} 查询失败: {e}")
                doc_chunks[doc_id] = {}
        expanded: Dict[str, str] = {}
        for cid, (doc_id, start, end) in cid_to_range.items():
            idx_map = doc_chunks.get(doc_id, {})
            texts = [idx_map[i] for i in range(start, end + 1) if i in idx_map]
            expanded[cid] = "\n".join(texts) if texts else ""
        return expanded

    def _generate_summary(self, text: str) -> str:
        sample = text[:SUMMARY_MAX_CHARS]
        prompt = (
            "请用3到5句话概括以下文档的核心内容，语言简洁专业，覆盖主要主题和关键信息：\n\n"
            f"{sample}"
        )
        try:
            summary = get_llm().generate(
                prompt, options={"num_ctx": 2048, "temperature": 0.1}, timeout=60
            ).strip()
            return summary
        except Exception as e:
            print(f"[Summary] 生成失败（不影响索引）: {e}")
        return ""

    def add_document(self, filename: str, content: bytes,
                     ocr_enabled: Optional[bool] = None) -> Dict[str, Any]:
        with self._meta_lock:
            for existing_id, meta in self._meta.items():
                if meta.get("filename") == filename:
                    return {
                        "filename": filename,
                        "doc_id":   existing_id,
                        "chunks":   meta.get("chunks", 0),
                        "chars":    meta.get("chars", 0),
                        "duplicate": True,
                    }

        size_mb = len(content) / 1024 / 1024
        if size_mb > 200:
            raise ValueError(
                f"文件过大（{size_mb:.1f} MB），超过 200 MB 限制。请拆分后分批上传。"
            )
        if len(content) == 0:
            raise ValueError("文件内容为空，请检查文件是否损坏。")

        doc_id = str(uuid.uuid4())
        suffix = Path(filename).suffix.lower()

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        effective_ocr = ocr_enabled if ocr_enabled is not None else OCR_ENABLED
        try:
            text = parse_document(tmp_path, filename, ocr_enabled=effective_ocr)
        finally:
            os.unlink(tmp_path)

        if not text.strip():
            hint = ""
            if suffix in (".docx", ".pptx", ".ppt"):
                hint = "文件可能仅包含图片/图形，无可提取的文字内容。"
            elif suffix == ".pdf":
                if not effective_ocr:
                    hint = (
                        "检测到扫描版PDF（图片型），OCR未启用。"
                        "请在上传时开启「OCR识别」开关后重新上传。"
                        "若Tesseract/Poppler尚未安装，请先完成安装：\n"
                        "  Tesseract: https://github.com/UB-Mannheim/tesseract/wiki\n"
                        "  Poppler:   https://github.com/oschwartz10612/poppler-windows/releases/"
                    )
                else:
                    hint = (
                        "OCR已启用但未识别到文字，可能原因：\n"
                        "· 图片质量过低或分辨率不足\n"
                        "· Tesseract/Poppler路径配置错误\n"
                        "· 语言包未安装（需要 chi_sim / eng）\n"
                        "请查看服务端日志获取详细信息。"
                    )
            raise ValueError(f"无法从 {filename} 提取文本。{hint}")

        chunks = self.splitter.split_text(text)
        if not chunks:
            raise ValueError(f"{filename} 内容过短，无法建立索引")

        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "doc_id":       doc_id,
                    "filename":     filename,
                    "chunk_index":  i,
                    "total_chunks": len(chunks),
                },
            )
            for i, chunk in enumerate(chunks)
        ]

        # 限制批次大小，避免超过Ollama模型的max_batch限制
        _CHROMA_BATCH = min(80, EMBED_BATCH_SIZE)  # 使用EMBED_BATCH_SIZE和80中较小的值
        print(f"[Upload] {filename}: 开始向量化，共 {len(docs)} 个chunks，分 { (len(docs) + _CHROMA_BATCH - 1) // _CHROMA_BATCH } 批")

        try:
            for _i in range(0, len(docs), _CHROMA_BATCH):
                batch = docs[_i: _i + _CHROMA_BATCH]
                _run_with_timeout(
                    self.store.add_documents, (batch,),
                    timeout_sec=120,
                    desc=f"向量化第{_i // _CHROMA_BATCH + 1}批",
                )
        except Exception as e:
            try:
                col = self._chroma.get_or_create_collection(COLLECTION_NAME)
                partial = col.get(where={"doc_id": {"$eq": doc_id}})
                if partial["ids"]:
                    col.delete(ids=partial["ids"])
            except Exception:
                pass
            raise ValueError(
                f"向量库写入失败：{e}\n"
                "请检查文档向量模型的 API 配置或 Ollama 服务后重新上传。"
            )

        with self._meta_lock:
            self._meta[doc_id] = {
                "filename": filename,
                "chunks":   len(chunks),
                "chars":    len(text),
                "summary":  "",
            }
            self._save_meta()

        if SUMMARY_ENABLED:
            t = threading.Thread(
                target=self._generate_and_save_summary,
                args=(doc_id, text),
                daemon=True,
            )
            t.start()

        with self._bm25_lock:
            self._bm25_dirty = True
        self._trigger_bm25_rebuild()

        return {
            "doc_id":   doc_id,
            "filename": filename,
            "chunks":   len(chunks),
            "chars":    len(text),
            "summary":  "生成中…",
        }

    def _generate_and_save_summary(self, doc_id: str, text: str) -> None:
        filename = self._meta.get(doc_id, {}).get("filename", doc_id)
        print(f"[Summary] 等待生成摘要: {filename}")
        with self._summary_sem:
            print(f"[Summary] 开始生成摘要: {filename}")
            summary = self._generate_summary(text)
        with self._meta_lock:
            if doc_id in self._meta:
                self._meta[doc_id]["summary"] = summary
                self._save_meta()
                print(f"[Summary] 已保存摘要（{len(summary)} 字）")

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._meta_lock:
            return [
                {"doc_id": doc_id, **meta}
                for doc_id, meta in self._meta.items()
            ]

    def delete_document(self, doc_id: str) -> None:
        with self._meta_lock:
            if doc_id not in self._meta:
                raise KeyError(f"文档 {doc_id} 不存在")
        col = self._chroma.get_or_create_collection(COLLECTION_NAME)
        result = col.get(where={"doc_id": {"$eq": doc_id}})
        if result["ids"]:
            col.delete(ids=result["ids"])
        with self._meta_lock:
            if doc_id in self._meta:
                del self._meta[doc_id]
            self._save_meta()
        with self._bm25_lock:
            self._bm25_dirty = True
        self._trigger_bm25_rebuild()

    def search(self, query: str, top_k: int = TOP_K, skip_rewrite: bool = False) -> List[Dict[str, Any]]:
        with self._meta_lock:
            has_docs = bool(self._meta)
        if not has_docs:
            return []
        self._ensure_bm25()
        fetch_k = top_k * RERANK_FACTOR
        if skip_rewrite or not QUERY_REWRITE:
            queries = [query]
        else:
            queries = self._rewrite_query(query)
        ranked_lists: List[List[Dict[str, Any]]] = []
        for q in queries:
            vec = self._vector_search(q, fetch_k)
            if vec:
                ranked_lists.append(vec)
        if HYBRID_SEARCH and self._bm25 is not None:
            bm25 = self._bm25_search(query, fetch_k)
            if bm25:
                ranked_lists.append(bm25)
        if not ranked_lists:
            return []
        candidates = (
            ranked_lists[0][:fetch_k]
            if len(ranked_lists) == 1
            else self._rrf_merge(ranked_lists)[:fetch_k]
        )
        if self._reranker and len(candidates) > top_k:
            pairs = [[query, c["content"]] for c in candidates]
            try:
                rerank_scores = self._reranker.compute_score(pairs, normalize=True)
                for c, s in zip(candidates, rerank_scores):
                    c["score"] = round(float(s), 4)
                candidates.sort(key=lambda x: x["score"], reverse=True)
            except Exception as e:
                print(f"[Reranker] 精排失败，使用 RRF 顺序: {e}")
        top_candidates = self._deduplicate_by_overlap(candidates, top_k)
        expanded_map = self._expand_contexts_batch(top_candidates)
        final_results = []
        with self._meta_lock:
            meta_snapshot = dict(self._meta)
        for c in top_candidates:
            doc_info = meta_snapshot.get(c["doc_id"], {})
            context  = expanded_map.get(c["chroma_id"], "") or c["content"]
            final_results.append({
                "content":         c["content"],
                "context_content": context,
                "summary":         doc_info.get("summary", ""),
                "filename":        c["filename"],
                "doc_id":          c["doc_id"],
                "chunk_index":     c["chunk_index"],
                "total_chunks":    c["total_chunks"],
                "score":           c["score"],
            })
        return final_results

    def _deduplicate_by_overlap(self, candidates: List[Dict[str, Any]], top_k: int,
                                 overlap_threshold: float = 0.6) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        covered: Dict[str, List[Tuple[int, int]]] = {}
        for c in candidates:
            if len(kept) >= top_k:
                break
            doc_id = c["doc_id"]
            idx    = c["chunk_index"]
            total  = c["total_chunks"]
            start  = max(0, idx - CONTEXT_WINDOW)
            end    = min(total - 1, idx + CONTEXT_WINDOW)
            span   = set(range(start, end + 1))
            skip = False
            for prev_start, prev_end in covered.get(doc_id, []):
                prev_span = set(range(prev_start, prev_end + 1))
                union = len(span | prev_span)
                inter = len(span & prev_span)
                if union > 0 and inter / union >= overlap_threshold:
                    skip = True
                    break
            if not skip:
                kept.append(c)
                covered.setdefault(doc_id, []).append((start, end))
        return kept

    def build_contextual_query(self, query: str, history: List[Dict[str, str]],
                                max_history_turns: int = 3) -> str:
        if not history or not QUERY_REWRITE:
            return query
        recent = history[-(max_history_turns * 2):]
        if not recent:
            return query
        history_text = "\n".join(
            f"{'用户' if t['role'] == 'user' else '助手'}：{t['content'][:200]}"
            for t in recent
        )
        prompt = (
            '以下是一段对话历史和用户的最新问题。\n'
            '如果最新问题是追问或含有指代（如"这个"、"上述"、"继续"等），'
            '请结合历史将其改写为一个独立、完整的检索查询；'
            '如果问题本身已经独立清晰，直接输出原问题即可。\n'
            '只输出改写后的查询，不要其他内容。\n\n'
            f'对话历史：\n{history_text}\n\n'
            f'最新问题：{query}\n\n'
            '改写后的查询：'
        )
        try:
            rewritten = get_llm().generate(
                prompt, options={"num_ctx": 1024, "temperature": 0.1}, timeout=15
            ).strip()
            if rewritten and rewritten != query:
                return rewritten
        except Exception as e:
            print(f"[ContextQuery] 失败（使用原始查询）: {e}")
        return query

    def stream_answer(self, query: str, chunks: List[Dict[str, Any]],
                      model: Optional[str] = None,
                      history: Optional[List[Dict[str, str]]] = None) -> Iterator[str]:
        if chunks:
            context = "\n\n".join(
                f"【来源{i} | {c['filename']}】\n{c.get('context_content', c['content'])}"
                for i, c in enumerate(chunks, 1)
            )
        else:
            context = "（知识库中暂无相关文档，请先上传相关文件后再提问）"

        system_content = (
            "你是公众电气股份有限公司的知识库智能助手。\n"
            "你的核心任务是：根据检索到的参考文档，基于检索到的参考文档，提供准确、专业、有依据的回答。，给出专业、清晰的回答。\n"
            "严格要求：\n"
            "- 从参考文档中摘取与问题最相关的关键内容，保持原意，必要时可适当截取，不要求完整逐字复制全文，其次提炼信息后重新组织语言增加表达字数\n"
            "- 引用具体数据或说法时，在句末标注来源，例如【来源1】\n"
            "- 在原文基础上进行总结、归纳和解释，使用清晰、有条理的语言回答用户问题，如果多个来源信息互补，请综合归纳后统一回答\n"
            "- 如果文档信息不足，请明确说明：“知识库中暂无足够信息回答该问题”，回答应专业、简洁、逻辑清晰，避免重复，不要捏造内容\n"
            "- 始终用中文回答，语言简洁、专业、有条理"
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]
        if history:
            for turn in history[-6:]:
                messages.append({"role": turn["role"], "content": turn["content"][:1500]})
        user_content = (
            f"以下是从知识库检索到的参考文档：\n\n{context}\n\n"
            f"请根据以上文档，回答我的问题：{query}"
        )
        messages.append({"role": "user", "content": user_content})

        yield from get_llm().stream(
            messages, model=model,
            options={"num_ctx": NUM_CTX, "temperature": 0.4, "top_p": 0.9},
        )


# ─── 单例 ─────────────────────────────────────────────────────────────────────

_engine: Optional[RAGEngine] = None
_engines = {}
_engine_lock = threading.RLock()


def get_engine() -> RAGEngine:
    global _engine
    config = embedding_config.snapshot(require_key=False)
    key = fingerprint(config)
    with _engine_lock:
        if key not in _engines:
            _engines[key] = RAGEngine(config)
        else:
            _engines[key].embeddings.update_credentials(config)
        _engine = _engines[key]
        return _engine
