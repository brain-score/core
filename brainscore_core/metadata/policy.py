"""Protect provenance based on the approved document, never the proposal."""

from .contract import FIELD_SPECS, LIST_PATHS, get_path, source_kind

# Scoring configuration and identity are outside the descriptive editor.
FIXED_PATHS = {"/model/visual_degrees", "/model/visual_degrees_description"}


def related(a, b):
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def evidence(entry, path):
    assertions = [a for a in entry.get("assertions", []) if related(a["path"], path)]
    sources = entry.get("sources", {})
    refs = {ref for a in assertions for ref in a.get("sources", [])}
    return assertions, {ref: sources[ref] for ref in refs}


def editability(entry, path):
    if path in FIXED_PATHS:
        return False, "Scoring configuration is managed separately."
    _, sources = evidence(entry, path)
    kinds = {source_kind(source) for source in sources.values()}
    if "paper" in kinds or "huggingface" in kinds:
        return False, "Backed by a paper or Hugging Face source."
    value = get_path(entry, path)
    if value is None or value == "" or value == []:
        return True, "Undocumented; add a source with your proposal."
    if "unreviewed" in kinds:
        return False, "Source review is needed before this field can be edited."
    if kinds and kinds <= {"other"}:
        return True, "Editable with a supporting source."
    return False, "Source review is needed before this field can be edited."


def protected_changes(before, after):
    changed = []
    for path in (*FIELD_SPECS, *LIST_PATHS):
        old_evidence = evidence(before, path)
        new_evidence = evidence(after, path)
        if (
            get_path(before, path) != get_path(after, path)
            or old_evidence != new_evidence
        ):
            if not editability(before, path)[0]:
                changed.append(path)
            # Self-certifying a field as verified also requires reviewer override.
            elif is_verified(after, path):
                changed.append(path)
    if before.get("legacy", {}) != after.get("legacy", {}):
        changed.append("/legacy")
    return sorted(set(changed))


def is_verified(entry, path):
    """A field-specific assertion overrides an inherited status, not its sources."""
    assertions = [
        a
        for a in entry.get("assertions", [])
        if path == a["path"] or path.startswith(a["path"] + "/")
    ]
    if not assertions:
        return False
    return max(assertions, key=lambda a: len(a["path"]))["status"] == "verified"


def locked(entry, path, fixed, stated):
    """Status lock of a path whose value is ``stated`` or not (benchmark rule).

    A path in ``fixed`` is locked. A stated value is locked when ``is_verified``.
    A path with no stated value is locked only by a ``verified`` assertion on the
    path itself, not by one on its section.
    """
    if path in fixed:
        return True
    if stated:
        return is_verified(entry, path)
    return any(
        a["path"] == path and a["status"] == "verified"
        for a in entry.get("assertions", [])
    )


def verified_changes(before, after, paths, fixed):
    """Protected changes of one benchmark entry, by status only.

    Reports each path of ``paths`` where a field that is locked in ``before``
    has another value, companion or evidence in ``after``; any change of a path
    in ``fixed``; and each path that is verified in ``after`` and was not in
    ``before`` (self-certification). When ``after`` is None (the entry left the
    file), reports the verified paths of ``before``.
    """
    from .benchmarks import field_state

    def verified(entry, path):
        return locked(entry, path, (), field_state(entry, path)[3])

    if after is None:
        return sorted(path for path in paths if verified(before, path))
    changed = []
    for path in paths:
        differs = field_state(before, path) != field_state(after, path) or evidence(
            before, path
        ) != evidence(after, path)
        was = verified(before, path)
        if (differs and (was or path in fixed)) or (verified(after, path) and not was):
            changed.append(path)
    return sorted(changed)
