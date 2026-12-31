"""Independent format versions and reviewed evaluation compatibility."""
from __future__ import annotations

import hashlib
from pathlib import Path

FRAMEWORK_VERSION = "0.5.0"
WORKSPACE_VERSION = 1
SCHEMA_VERSION = 1
EVALUATION_VERSION = 1

# No format markers were stored by 0.3 and 0.4. Both layouts use schema 1.
FORMATS = {"workspace_version": WORKSPACE_VERSION, "schema_version": SCHEMA_VERSION}


def check_version(data, key, supported):
    version = data.get(key, 1)
    if type(version) is not int or version != supported:
        raise ValueError(f"Unsupported {key}={version!r}. This engine supports {supported}.")
    return version


def check_formats(data):
    for key, supported in FORMATS.items():
        check_version(data, key, supported)


# Official v0.3.0 and v0.4.0 contain identical sources for these three files.
# Both LF and CRLF were shipped. Preserve the original digest and group key.
_LEGACY = {
    "@evaluator.py": (
        "8c0cacb21871d20f8e952f977dd2a51d834f89da147ed92b1005ecaae1275376",
        "5728878147d382b7a313d514aaf87ff9c15377a3bef4e878389797a4586e0c8e",
    ),
    "@evaluation_protocol.py": (
        "1eca5b8dbf776e5abe275d60b571d00cf9fc9604a2d0546ea651970e370a481b",
        "eda71bd42be51c1f16d858ccec8cde970142164ea633dbe7e37ae12dee930787",
    ),
    "@tracker.py": (
        "7f422f1e45d6a35d436fa4a94c9067a8c78d7c25bf61b7b3629131444c4f7270",
        "3ca120e9e9ff33bc26c83402df91bf0cfbcb4677d6bd7b137226254d76241721",
    ),
}
_REVIEWED_RULES = "846a76385b09c2f6b2f0a1885ba925b1e372cba3949801e6936ad525309f2e76"


def evaluation_hashes(entry):
    """Separate evaluation semantics from logging, CLI and reporting changes."""
    current = {}
    for name in ("evaluator.py", "evaluation_rules.py"):
        source = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        current["@" + name] = hashlib.sha256(source).hexdigest()
    if "evaluation_version" in entry:
        check_version(entry, "evaluation_version", EVALUATION_VERSION)
        return {**current, "@evaluation_version": EVALUATION_VERSION}

    saved = entry.get("hashes", {})
    if (current["@evaluator.py"] != _LEGACY["@evaluator.py"][0]
            or current["@evaluation_rules.py"] != _REVIEWED_RULES
            or not isinstance(saved, dict)
            or any(saved.get(k) not in options for k, options in _LEGACY.items())):
        raise ValueError("Unrecognized legacy evaluation code. Restore the original engine or use a new protocol.")
    return {k: saved[k] for k in _LEGACY}
