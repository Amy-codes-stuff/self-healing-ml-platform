import hashlib
import io
import zipfile

import pytest

from release.fetch import FILES, unpack
from release.gate import decide
from release.package import break_labels

LIMITS = {"min_macro_f1": 0.896, "max_p95_ms": 100, "min_messages": 1000}
GOOD = {"macro_f1": 0.908, "p95_ms": 12.0, "messages": 1000}


def test_good_model_passes_and_limits_are_inclusive():
    assert decide(GOOD, LIMITS) == []
    assert decide({"macro_f1": 0.896, "p95_ms": 100, "messages": 1000}, LIMITS) == []


@pytest.mark.parametrize("change, reason", [
    ({"macro_f1": 0.8959}, "macro-F1"),
    ({"macro_f1": float("nan")}, "macro-F1"),
    ({"p95_ms": 100.1}, "p95"),
    ({"messages": 999}, "messages"),
])
def test_bad_model_is_blocked(change, reason):
    reasons = decide({**GOOD, **change}, LIMITS)
    assert len(reasons) == 1 and reason in reasons[0]


def make_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name in FILES:
            z.writestr(name, name)
        z.writestr("../outside.txt", "ignored")
    return buffer.getvalue()


def test_unpack_checks_the_file_and_takes_only_model_files(tmp_path):
    data, out = make_zip(), tmp_path / "model"
    with pytest.raises(ValueError, match="checksum mismatch"):
        unpack(data, "0" * 64, out)
    assert not out.exists()
    unpack(data, hashlib.sha256(data).hexdigest(), out)
    assert sorted(p.name for p in out.iterdir()) == sorted(FILES)
    assert not (tmp_path / "outside.txt").exists()


def test_break_labels_mixes_up_intents_without_losing_any():
    names = [f"intent{i}" for i in range(8)]
    config = break_labels({"id2label": {str(i): n for i, n in enumerate(names)}})
    changed = [config["id2label"][str(i)] for i in range(8)]
    assert sorted(changed) == names
    assert sum(a != b for a, b in zip(changed, names)) == 5
