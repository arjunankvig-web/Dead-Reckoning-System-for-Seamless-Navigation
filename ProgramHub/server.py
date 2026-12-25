import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).parent
PROGRAMS = ROOT.parent / "Programs"
PYTHON = ROOT / ".venv" / "bin" / "python"
PYTHON_EXECUTABLE = str(PYTHON if PYTHON.exists() else sys.executable)


def request_flag(payload, name, default=True):
    value = payload.get(name, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def program_list():
    programs = []
    for path in sorted(PROGRAMS.glob("*.py")):
        source = path.read_text(encoding="utf-8", errors="ignore")
        title = next(
            (
                line.lstrip("# ").strip()
                for line in source.splitlines()
                if line.startswith("#")
                and line.lstrip("# ").strip()
                and any(character.isalpha() for character in line)
            ),
            path.stem,
        )
        programs.append(
            {
                "id": path.stem.lower(),
                "name": path.stem,
                "title": title,
                "file": path.name,
                "size": path.stat().st_size,
            }
        )
    return programs


def artifact_path(program_name):
    return ROOT / "artifacts" / f"{Path(program_name).stem}.png"


def collect_artifact(program_name):
    """Return the URL of the plot this run produced, if it made one."""
    artifact = artifact_path(program_name)
    if artifact.is_file():
        return f"/artifacts/{artifact.name}"
    return None


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/programs":
            self.send_json({"programs": program_list()})
            return
        self.serve_file(self.path)

    def do_POST(self):
        if self.path != "/api/run":
            self.send_json({"error": "Route not found"}, 404)
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            if length < 0 or length > 1_000_000:
                raise ValueError("invalid request length")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("request body must be an object")
        except (ValueError, json.JSONDecodeError) as error:
            self.send_json({"error": f"Invalid request: {error}"}, 400)
            return
        requested = Path(str(payload.get("program", ""))).name
        scenario = str(payload.get("scenario", "Stationary"))
        target = PROGRAMS / requested
        if target.suffix != ".py" or not target.exists():
            self.send_json({"error": "Program not found"}, 404)
            return

        try:
            artifact = artifact_path(requested)
            artifact.parent.mkdir(exist_ok=True)
            # Remove the last run's plot so it can't be mistaken for this one's.
            artifact.unlink(missing_ok=True)
            environment = os.environ.copy()
            environment["PROGRAM_HUB_WEB"] = "1"
            environment["PROGRAM_HUB_OUTPUT"] = str(artifact)
            environment["MPLBACKEND"] = "Agg"
            environment["PROGRAM_HUB_SCENARIO"] = scenario
            environment["PROGRAM_HUB_GNSS"] = "1" if request_flag(payload, "gnss", default=False) else "0"
            environment["PROGRAM_HUB_MATCHING"] = "1" if request_flag(payload, "matching") else "0"
            result = subprocess.run(
                [PYTHON_EXECUTABLE, str(target)],
                cwd=PROGRAMS,
                capture_output=True,
                text=True,
                env=environment,
                timeout=120,
            )
            artifact_url = collect_artifact(requested)
            output = (result.stdout + result.stderr).strip()[-6000:]
            web_data = None
            for line in result.stdout.splitlines():
                if line.startswith("PROGRAM_HUB_RESULT:"):
                    try:
                        web_data = json.loads(line.removeprefix("PROGRAM_HUB_RESULT:"))
                        output = output.replace(line, "").strip()
                    except json.JSONDecodeError:
                        web_data = None
            self.send_json({
                "ok": result.returncode == 0,
                "output": output,
                "code": result.returncode,
                "data": web_data,
                "artifact": artifact_url,
            })
        except subprocess.TimeoutExpired as error:
            # The captured output can be bytes here, even with text=True.
            output = error.stdout or ""
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            output = output[-6000:]
            self.send_json({"ok": False, "output": output + "\nProcess timed out after 120 seconds.", "code": -1})

    def serve_file(self, request_path):
        request_path = urlsplit(request_path).path
        if request_path.startswith("/artifacts/"):
            target = (ROOT / request_path.lstrip("/")).resolve()
            if ROOT not in target.parents or target.suffix != ".png":
                self.send_error(403)
                return
            if not target.is_file():
                self.send_error(404)
                return
            body = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        relative = "index.html" if request_path in ("", "/") else request_path.lstrip("/")
        target = (ROOT / relative).resolve()
        if ROOT not in target.parents and target != ROOT:
            self.send_error(403)
            return
        if not target.is_file():
            self.send_error(404)
            return
        content_type = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}.get(target.suffix, "text/plain")
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Program Hub running at http://localhost:{port}")
    if host == "0.0.0.0":
        print(f"LAN access: http://<your-machine-ip>:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()