"""Local workbench. Waitress serializes requests, the simulation owns the GPU."""

import json
import os
import sys
import time
from multiprocessing import get_context

from flask import Flask, abort, render_template, request, send_from_directory
from waitress import serve

from run import ROOT, load_scenes, output_path, run

app = Flask(__name__)
app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost", "[::1]"]
scenes = load_scenes()
media = {
    "gt": "current_segmentation.png",
    "goal": "goal.png",
    "masks": "goal_segmentation.png",
    "layout": "step_J_layout_optimization/optimized_topdown.png",
    "video": "teleport.mp4",
    "placement": "our_result.png",
    "refined": "our_result_after_fix.png",
    "replay": "teleport_and_refine.mp4",
}
worker = None
current = None


def simulate(scene, folder, prompt):
    with (folder / "run.log").open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    sys.stdout.reconfigure(line_buffering=True)
    run(scene, folder, prompt)


def busy():
    return worker is not None and worker.is_alive()


@app.get("/")
def index():
    selected = current.name.split("-", 2)[2] if busy() else request.args.get("scene")
    return render_template("index.html", scenes=list(scenes), active=selected)


@app.get("/input/<name>")
def image(name):
    if name not in scenes:
        abort(404)
    return send_from_directory(scenes[name], "current.png")


@app.get("/result/<folder>/<key>")
def result(folder, key):
    if key not in media or folder in (".", ".."):
        abort(404)
    return send_from_directory(ROOT / "output" / folder, media[key])


@app.post("/run/<name>")
def launch(name):
    global worker, current
    if name not in scenes or not request.is_json or not isinstance(request.json, dict):
        abort(400)
    if busy():
        return {"error": "A simulation is already running."}, 409
    prompt = request.json.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return {"error": "Enter a task instruction."}, 400
    current = output_path(scenes[name])
    current.mkdir(parents=True)
    worker = get_context("spawn").Process(target=simulate, args=(scenes[name], current, prompt.strip()))
    worker.start()
    return {"folder": current.name}, 202


@app.get("/status/<name>")
def status(name):
    if name not in scenes:
        abort(404)
    running = busy()
    folder = max((ROOT / "output").glob(f"*-{name}"), default=None)
    base = dict(busy=running)
    if not folder:
        return dict(base, state="idle", prompt=(scenes[name] / "user_prompt.txt").read_text().strip())
    path = folder / "progress.json"
    if not path.exists():
        if folder == current and running:
            return dict(base, state="starting", folder=folder.name)
        return dict(base, state="error", error="Missing progress record.", folder=folder.name,
                    prompt=(scenes[name] / "user_prompt.txt").read_text().strip())
    record = json.loads(path.read_text())
    if folder == current and not running and worker.exitcode and record["state"] != "error":
        record.update(state="error", error=f"Simulation exited with code {worker.exitcode}.",
                      finished=path.stat().st_mtime)
    record["elapsed"] = record.get("finished", time.time()) - record["started"]
    if "plan" in record["times"]:
        record["plan"] = (folder / "plan.txt").read_text().split("[PLAN]")[-1].strip()
    if record["state"] == "done":
        record["refined"] = (folder / media["refined"]).is_file()
    log = folder / "run.log"
    if "offset" in request.args and log.is_file():
        with log.open("rb") as stream:
            offset = request.args.get("offset", type=int)
            if offset is None or not 0 <= offset < 2**63:
                abort(400)
            if request.args.get("folder") == folder.name:
                stream.seek(offset)
            record["log"] = stream.read(65536).decode(errors="replace")
            record["offset"] = stream.tell()
    return dict(record, folder=folder.name, busy=running)


if __name__ == "__main__":
    print("OrganizeIt is available at http://127.0.0.1:5050/", flush=True)
    serve(app, listen="127.0.0.1:5050 [::1]:5050", threads=1)
