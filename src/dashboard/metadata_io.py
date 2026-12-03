"""Close metadata files before parsing or exposing a reader to the application."""
import io,json
from pathlib import Path

def open_snapshot(path):
    # read_bytes closes the underlying handle before JSON decoding and caching.
    raw=Path(path).read_bytes()
    return io.StringIO(raw.decode('utf-8'))

def read_json(path):
    with open_snapshot(path) as stream:return json.load(stream)
