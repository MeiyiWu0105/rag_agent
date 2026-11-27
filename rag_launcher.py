"""Portable Windows launcher: same bat/exe toggles service on and off."""
import argparse
import hmac
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser


APP_ID = "RAGPortable"
DEFAULTS = {
    "host": "127.0.0.1", "port": 8001,
    "ollama_url": "http://localhost:11434",
    "embed_model": "shaw/dmeta-embedding-zh",
    "ocr_enabled": False,
}


def home():
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


def settings():
    values = dict(DEFAULTS)
    path = home() / "portable.json"
    if path.exists():
        values.update(json.loads(path.read_text(encoding="utf-8-sig")))
    values["port"] = int(values["port"])
    if not 1024 <= values["port"] <= 65535:
        raise ValueError("Port must be between 1024 and 65535.")
    if values["host"] not in {"127.0.0.1", "localhost", "0.0.0.0"}:
        raise ValueError("Host must be 127.0.0.1, localhost or 0.0.0.0.")
    return values


def state_path():
    return home() / "logs" / "service.json"


def read_state():
    try:
        return json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def request(port, path, token=None, timeout=2):
    headers = {"Authorization": "Bearer " + token} if token else {}
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}{path}", headers=headers,
        data=b"" if token else None,
    )
    # Control requests always go directly to this machine, regardless of VPN proxies.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def running():
    state = read_state()
    if not state:
        return None
    try:
        result = request(state["port"], "/api/portable/health")
        if result.get("app") == APP_ID and result.get("instance_id") == state.get("instance_id"):
            return state
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        pass
    return None


def url(port):
    return f"http://127.0.0.1:{port}/"


def check_port(port):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise RuntimeError(f"Port {port} is occupied. Stop the old service or change port in portable.json.") from None


def serve(values):
    root = home()
    for folder in ("data/chroma_db", "config", "logs", "cache"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    os.environ["CHROMA_PATH"] = str(root / "data" / "chroma_db")
    os.environ["MODEL_CONFIG_PATH"] = str(root / "config" / "model_config.json")
    os.environ["EMBEDDING_CONFIG_PATH"] = str(root / "config" / "embedding_config.json")
    os.environ["OLLAMA_URL"] = values["ollama_url"]
    os.environ["EMBED_MODEL"] = values["embed_model"]
    os.environ["OCR_ENABLED"] = str(bool(values["ocr_enabled"])).lower()
    os.environ.setdefault("HF_HOME", str(root / "cache" / "huggingface"))
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
    from urllib.parse import urlsplit
    no_proxy = {"localhost", "127.0.0.1", "::1", urlsplit(values["ollama_url"]).hostname or "localhost"}
    os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY", ""), *sorted(no_proxy)]))

    # Imports happen after portable paths are set; start/status/stop remain quick.
    import uvicorn
    from fastapi import Header, HTTPException
    from main import app

    state = {"port": values["port"], "pid": os.getpid(),
             "instance_id": secrets.token_hex(16), "control_token": secrets.token_urlsafe(32)}
    server = uvicorn.Server(uvicorn.Config(
        app, host=values["host"], port=values["port"],
        loop="asyncio", http="h11", ws="none", log_level="info",
    ))

    @app.get("/api/portable/health")
    def health():
        return {"app": APP_ID, "status": "running", "instance_id": state["instance_id"]}

    @app.post("/api/portable/shutdown")
    def shutdown(authorization: str = Header(default="")):
        if not hmac.compare_digest(authorization, "Bearer " + state["control_token"]):
            raise HTTPException(403, "Invalid control token")
        server.should_exit = True
        return {"status": "stopping"}

    check_port(values["port"])
    state_path().write_text(json.dumps(state), encoding="utf-8")
    try:
        server.run()
    finally:
        saved = read_state()
        if saved and saved.get("instance_id") == state["instance_id"]:
            state_path().unlink(missing_ok=True)


def start(values, browser=True):
    active = running()
    if active:
        print("RAG is already running: " + url(active["port"]), flush=True)
        if browser:
            webbrowser.open(url(active["port"]))
        return 0
    check_port(values["port"])
    log_dir = home() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command.append(str(Path(__file__).resolve()))
    command.extend(["serve", "--port", str(values["port"])])
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               PYINSTALLER_RESET_ENVIRONMENT="1")
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
    with (log_dir / "rag.log").open("a", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=home(), env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    print("Starting RAG; please wait...", flush=True)
    for _ in range(120):
        active = running()
        if active:
            print("RAG started: " + url(active["port"]), flush=True)
            if browser:
                webbrowser.open(url(active["port"]))
            return 0
        if child.poll() is not None:
            raise RuntimeError("Startup failed. See logs/rag.log.")
        time.sleep(1)
    raise RuntimeError("Startup is still pending. Check logs/rag.log; do not launch another copy.")


def stop():
    active = running()
    if not active:
        print("RAG is not running.", flush=True)
        return 0
    request(active["port"], "/api/portable/shutdown", active["control_token"], timeout=5)
    for _ in range(30):
        if not running():
            print("RAG stopped.", flush=True)
            return 0
        time.sleep(1)
    raise RuntimeError("Shutdown is still pending; check logs/rag.log.")


def main():
    parser = argparse.ArgumentParser(description="RAG: double click rag.bat to start/stop.")
    parser.add_argument("action", nargs="?", default="toggle",
                        choices=["toggle", "start", "stop", "status", "serve", "open", "log"])
    parser.add_argument("--port", "-Port", type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        values = settings()
        if args.port:
            values["port"] = args.port
            if not 1024 <= args.port <= 65535:
                raise ValueError("Port must be between 1024 and 65535.")
        if args.action == "serve":
            serve(values)
            return 0
        if args.action == "toggle":
            return stop() if running() else start(values, not args.no_browser)
        if args.action == "start":
            return start(values, not args.no_browser)
        if args.action == "stop":
            return stop()
        if args.action == "status":
            active = running()
            print("RAG is running: " + url(active["port"]) if active else "RAG is not running.")
            return 0
        if args.action == "open":
            active = running()
            if not active:
                raise RuntimeError("RAG is not running. Double-click rag.bat first.")
            webbrowser.open(url(active["port"]))
            return 0
        if args.action == "log":
            log = home() / "logs" / "rag.log"
            if log.exists():
                print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]))
            else:
                print("No log yet.")
            return 0
    except Exception as exc:
        print("ERROR: " + str(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
