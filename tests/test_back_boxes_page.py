import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from labeling.server import (
    Handler,
    back_boxes_items,
    back_boxes_queues,
    clean_box_entry,
    in_audit_sample,
)


def auto_entry(code, complete=True, ambiguous=(), missing=()):
    return {
        "code": code,
        "rotation": 0,
        "width": 800,
        "height": 600,
        "boxes": [{"cls": "table", "box": [10, 10, 500, 400]}],
        "complete": complete,
        "missing": list(missing),
        "ambiguous": list(ambiguous),
    }


def test_back_boxes_queues():
    # Codes chosen so that one complete entry is in the audit sample.
    sampled = next(str(c) for c in range(1000, 2000) if in_audit_sample(str(c)))
    not_sampled = next(str(c) for c in range(1000, 2000) if not in_audit_sample(str(c)))
    auto = {
        "11": auto_entry("11", complete=False, missing=["sodium"]),
        "22": auto_entry("22", ambiguous=["sodium"]),
        sampled: auto_entry(sampled),
        not_sampled: auto_entry(not_sampled),
        "99": auto_entry("99", complete=False),  # not a dev product
    }
    dev_codes = [not_sampled, "22", sampled, "33", "11"]  # 33: no auto entry

    queues = back_boxes_queues(dev_codes, auto)

    assert queues["review"] == ["22", "11"]
    assert queues["audit"] == [sampled]
    assert queues["all"] == [not_sampled, "22", sampled, "11"]


def test_back_boxes_queues_without_automatic_entries():
    """Readable labeled products without an automatic entry are to be boxed by
    hand (review); old-format or no-table ones have nothing to box."""
    auto = {"11": auto_entry("11", complete=False, missing=["sodium"])}
    labels = {
        "11": {"status": "linear"},
        "33": {"status": "ok"},
        "44": {"status": "linear"},
        "55": {"status": "old_format"},
        "66": {"status": "no_table"},
    }
    dev_codes = ["33", "44", "55", "66", "11", "77"]  # 77: no label

    queues = back_boxes_queues(dev_codes, auto, labels)

    assert queues["review"] == ["33", "44", "11"]
    assert queues["linear"] == ["44", "11"]
    assert queues["audit"] == []
    assert queues["all"] == ["33", "44", "11"]


def test_audit_sample_is_about_ten_percent():
    share = sum(in_audit_sample(str(c)) for c in range(10_000)) / 10_000
    assert 0.08 < share < 0.12


def test_back_boxes_items():
    auto = {"11": auto_entry("11", complete=False, missing=["sodium"])}
    checked = {"11": {"code": "11", "status": "ok", "boxes": []}}
    labels = {"11": {"code": "11", "sodium": 120.0, "basis": "100g", "x": 1}}

    items = back_boxes_items(["11", "22"], auto, checked, labels)

    assert items[0]["auto"] is auto["11"]
    assert items[0]["label"] is checked["11"]
    assert items[0]["values"]["sodium"] == 120.0
    assert items[0]["values"]["added_sugars"] is None
    assert "x" not in items[0]["values"]
    assert items[1] == {"code": "22", "auto": None, "label": None, "values": None}


GOOD = {
    "code": "789",
    "rotation": 90,
    "width": 1200,
    "height": 1600,
    "boxes": [{"cls": "sodium_value", "box": [10.4, 20, 30, 12]}],
    "status": "ok",
    "note": "  ",
    "extra": "dropped",
}


def test_clean_box_entry():
    assert clean_box_entry(GOOD) == {
        "code": "789",
        "rotation": 90,
        "width": 1200,
        "height": 1600,
        "boxes": [{"cls": "sodium_value", "box": [10, 20, 30, 12]}],
        "status": "ok",
        "note": None,
    }
    assert clean_box_entry({**GOOD, "status": "skip", "boxes": []})["boxes"] == []
    for bad in (
        {**GOOD, "code": "78a"},
        {**GOOD, "rotation": 45},
        {**GOOD, "status": "maybe"},
        {**GOOD, "width": 0},
        {**GOOD, "note": 3},
        {**GOOD, "boxes": [{"cls": "fat", "box": [1, 2, 3, 4]}]},
        {**GOOD, "boxes": [{"cls": "table", "box": [1, 2, 0, 4]}]},
        {**GOOD, "boxes": [{"cls": "table", "box": [float("nan"), 2, 3, 4]}]},
    ):
        assert clean_box_entry(bad) is None, bad


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(Handler, "back_boxes_file", tmp_path / "boxes" / "me.jsonl")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", Handler.back_boxes_file
    httpd.shutdown()
    httpd.server_close()


def post(url, body):
    request = urllib.request.Request(url, data=body, method="POST")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_malformed_back_boxes_post_is_rejected(server):
    base, path = server
    url = f"{base}/api/back-boxes/label"

    for body in (
        b"not json",
        b"[1, 2]",
        json.dumps({**GOOD, "rotation": 45}).encode(),
        json.dumps({**GOOD, "boxes": [{"cls": "table", "box": [1, 2]}]}).encode(),
    ):
        assert post(url, body)[0] == 400, body
    assert not path.exists()


def test_back_boxes_post_is_appended(server):
    base, path = server

    status, reply = post(f"{base}/api/back-boxes/label", json.dumps(GOOD).encode())

    assert (status, reply) == (200, {"ok": True})
    (line,) = path.read_text().splitlines()
    saved = json.loads(line)
    assert saved["boxes"] == [{"cls": "sodium_value", "box": [10, 20, 30, 12]}]
    assert "extra" not in saved and len(saved["saved_at"]) == 19
