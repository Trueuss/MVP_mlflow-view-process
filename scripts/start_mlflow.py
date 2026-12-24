"""Cross-platform launcher for the local MLflow Tracking Server (Windows / Linux / macOS)."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.utils import configure_utf8_console, load_tracking_config, resolve_workspace_root
from experiment_manager.workspace import find_mlflow_command


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        try:
            return sock.connect_ex((host, port)) == 0
        except OSError:
            return False


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description="Start local MLflow Tracking Server (cross-platform).")
    parser.add_argument("--workspace", default=None, help="Workspace root directory.")
    parser.add_argument("--storage-dir", default=None, help="MLflow storage directory (default: <workspace>/mlflow_storage).")
    parser.add_argument("--host", default=None, help="Host interface to bind (default from configs/tracking.yaml, 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help="Port to listen on (default from configs/tracking.yaml, 5000).")
    parser.add_argument("--workers", type=int, default=1, help="Worker count (default: 1 for SQLite stability).")
    parser.add_argument("--mlflow-exe", default=None, help="Optional explicit path to mlflow or python executable.")
    parser.add_argument("--background", action="store_true", help="Launch server detached in background.")
    args = parser.parse_args()

    ws = resolve_workspace_root(args.workspace)
    cfg = load_tracking_config(ws)
    mlf_cfg = cfg.get("mlflow", {})
    host = str(args.host or mlf_cfg.get("host") or "127.0.0.1")
    port = int(args.port or mlf_cfg.get("port") or 5000)
    storage_dir = Path(args.storage_dir).expanduser().resolve() if args.storage_dir else (ws / "mlflow_storage")
    artifacts_dir = storage_dir / "artifacts"
    db_path = storage_dir / "mlflow.db"

    cmd_prefix = find_mlflow_command(ws, explicit_exe=args.mlflow_exe)
    if not cmd_prefix:
        print(
            "[ERROR] Could not locate an MLflow installation. "
            "Install mlflow in a dedicated env (e.g. `mlflow-server`) and map "
            "`envs.mlflow_server` in `configs/env.local.yaml`, or pass `--mlflow-exe`.",
            file=sys.stderr,
        )
        return 1

    if _port_in_use(host, port):
        print(
            f"[ERROR] {host}:{port} is already accepting connections. "
            "Stop the existing server or choose another port with --port.",
            file=sys.stderr,
        )
        return 1

    storage_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    backend_uri = f"sqlite:///{db_path.as_posix()}"
    artifacts_dest = f"file:///{artifacts_dir.as_posix()}"
    ui_url = f"http://{host}:{port}"

    full_cmd = [
        *cmd_prefix,
        "server",
        "--backend-store-uri",
        backend_uri,
        "--serve-artifacts",
        "--artifacts-destination",
        artifacts_dest,
        "--host",
        host,
        "--port",
        str(port),
        "--workers",
        str(args.workers),
    ]

    env = dict(os.environ)
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"

    print("Starting MLflow Tracking Server...")
    print(f"  Command    : {' '.join(full_cmd)}")
    print(f"  Backend DB : {backend_uri}")
    print(f"  Artifacts  : {artifacts_dest}")
    print(f"  UI / API   : {ui_url}")

    if args.background:
        out_log = storage_dir / "mlflow_server.out.log"
        err_log = storage_dir / "mlflow_server.err.log"
        out_fh = out_log.open("w", encoding="utf-8", errors="replace")
        err_fh = err_log.open("w", encoding="utf-8", errors="replace")
        kwargs: dict[str, object] = {
            "env": env,
            "stdout": out_fh,
            "stderr": err_fh,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(full_cmd, **kwargs)  # type: ignore[arg-type]
        print(f"  Started PID: {proc.pid}")
        print(f"  Logs       : {out_log} | {err_log}")
        return 0

    try:
        return subprocess.call(full_cmd, env=env)
    except KeyboardInterrupt:
        print("\nMLflow server stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
