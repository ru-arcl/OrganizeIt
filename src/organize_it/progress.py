"""One simulation process publishes a small, atomic snapshot for the viewer."""

import json
import time

_status = {}


def start(folder, prompt):
    global _path
    _path = folder / "progress.json"
    _status.clear()
    update(state="running", stage="Loading models", started=time.time(), prompt=prompt, times={})


def update(*, ready=None, **changes):
    _status.update(changes)
    if ready:
        _status["times"][ready] = time.time() - _status["started"]
    if changes.get("state") in ("done", "error"):
        _status["finished"] = time.time()
    tmp = _path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_status))
    tmp.replace(_path)


def objects(key, names):
    total = len(names)
    for index, name in enumerate(names):
        update(**{key: dict(done=index, total=total, current=name)})
        yield name
    update(**{key: dict(done=total, total=total, current=None)})
