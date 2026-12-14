"""Validate PR metadata as data, using trusted installed code and GitHub reads."""

import argparse
import ast
import base64
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from urllib.parse import quote
from .contract import load, MetadataError, MAX_BYTES
from .policy import protected_changes, verified_changes
from .vocabularies import vocabulary_warnings


def api(path):
    request = Request(
        "https://api.github.com" + path,
        headers={
            "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def pages(path):
    result = []
    for page in range(1, 31):
        values = api(path + f"?per_page=100&page={page}")
        result.extend(values)
        if len(values) < 100:
            return result
    raise MetadataError("PR is too large for metadata validation")


def content(repository, path, ref):
    value = api(
        f"/repos/{repository}/contents/{quote(path, safe='/')}?ref={quote(ref, safe='')}"
    )
    if (
        value.get("type") != "file"
        or value.get("size", 0) > MAX_BYTES
        or value.get("encoding") != "base64"
    ):
        raise MetadataError("Invalid metadata file")
    return base64.b64decode(value["content"]).decode()


def registered_identifiers(code):
    """Literal ``benchmark_registry['...']`` keys of a plugin ``__init__.py``.

    The code is parsed with ``ast`` and never imported or executed.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError):
        raise MetadataError("The benchmark registration could not be read") from None
    registrations = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == "benchmark_registry"
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
            ):
                registrations.add(target.slice.value)
    return registrations


def roots_of(root, benchmark_root=None):
    """The (kind, root) pairs of a check; a single root is the model root."""
    roots = [("models", root)] if isinstance(root, str) else list(root)
    if benchmark_root:
        roots.append(("benchmarks", benchmark_root))
    return [(kind, value.rstrip("/")) for kind, value in roots]


def check_pr(repository, number, domain, root, head_sha=None, benchmark_root=None):
    """Check the metadata files of a PR.

    ``root`` is the model root, or a list of (kind, root) pairs with the kind
    ``models`` or ``benchmarks``. A file is checked with the rules of the kind
    whose root contains it.
    """
    from .contract import read_yaml

    roots = roots_of(root, benchmark_root)
    pr = api(f"/repos/{repository}/pulls/{number}")
    if pr["base"]["repo"]["full_name"] != repository:
        raise MetadataError("Repository mismatch")
    if head_sha and pr["head"]["sha"] != head_sha:
        raise MetadataError(
            "The PR head changed; rerun validation for the latest revision"
        )
    findings = []
    for item in pages(f"/repos/{repository}/pulls/{number}/files"):
        path = item["filename"]
        previous = item.get("previous_filename", "")

        def root_of(candidate):
            if candidate.rsplit("/", 1)[-1] not in {"metadata.yaml", "metadata.yml"}:
                return None
            matches = [
                (kind, value)
                for kind, value in roots
                if candidate.startswith(value + "/")
            ]
            return max(matches, key=lambda match: len(match[1])) if matches else None

        match = root_of(path) or root_of(previous)
        if match is None:
            continue
        kind, root = match
        if kind == "benchmarks":
            findings.extend(
                check_benchmark_file(repository, pr, domain, root, item, read_yaml)
            )
            continue
        if item["status"] in {"renamed", "removed"}:
            raise MetadataError("Metadata removal/rename requires a separate migration")
        if len(path[len(root + "/") :].split("/")) != 2:
            raise MetadataError(
                "Metadata must be inside one registered plugin directory"
            )
        raw = content(pr["head"]["repo"]["full_name"], path, pr["head"]["sha"])
        header = read_yaml(raw)
        old_raw = (
            content(repository, path, pr["base"]["sha"])
            if item["status"] != "added"
            else None
        )
        old_header = read_yaml(old_raw) if old_raw is not None else {}
        was_v2 = (
            isinstance(old_header, dict) and old_header.get("schema_version") == "2.0"
        )
        if not isinstance(header, dict) or header.get("schema_version") != "2.0":
            if was_v2:
                raise MetadataError("Metadata cannot be downgraded to a legacy schema")
            continue
        after = load(raw, domain)
        if "benchmarks" in after:
            raise MetadataError(
                f"{path}: a benchmark document must be below the benchmark root"
            )
        if item["status"] == "added":
            findings.append(
                {
                    "path": path,
                    "migration": "initial v2 publication requires a merged PR",
                }
            )
        if item["status"] != "added":
            if was_v2:
                before = load(old_raw, domain)
                if "benchmarks" in before:
                    raise MetadataError(
                        f"{path}: a metadata file cannot change its document kind"
                    )
                if set(before["models"]) != set(after["models"]):
                    raise MetadataError(
                        "Model additions/removals require a registration migration"
                    )
                for key, entry in before["models"].items():
                    changed = protected_changes(entry, after["models"][key])
                    if changed:
                        findings.append(
                            {"path": path, "model": key, "protected_fields": changed}
                        )
            else:
                findings.append(
                    {
                        "path": path,
                        "migration": "legacy-to-v2 conversion requires a merged PR",
                    }
                )
        warnings = vocabulary_warnings(after)
        if warnings:
            findings.append({"path": path, "vocabulary_warnings": warnings})
        findings.append(
            {"path": path, "models": list(after["models"]), "status": "valid"}
        )
    return findings


def is_v2(header):
    return isinstance(header, dict) and header.get("schema_version") == "2.0"


def check_benchmark_file(repository, pr, domain, root, item, read_yaml):
    """The rules of design section 3.5 for one file below the benchmark root."""
    from .benchmarks import FIELD_SPECS, FIXED_PATHS

    path = item["filename"]
    status = item["status"]
    findings = []
    if status in {"removed", "renamed"}:
        old_path = path if status == "removed" else item.get("previous_filename", "")
        old_raw = content(repository, old_path, pr["base"]["sha"])
        if is_v2(read_yaml(old_raw)):
            raise MetadataError(
                f"{old_path}: a v2 metadata file cannot be removed or renamed"
            )
        if status == "removed":
            return [{"path": path, "legacy_removed": "a legacy file may be deleted"}]
        if path.rsplit("/", 1)[0] != old_path.rsplit("/", 1)[0]:
            raise MetadataError(
                f"{old_path}: a legacy file may be renamed only in its own folder"
            )
        findings.append({"path": old_path, "legacy_removed": f"renamed to {path}"})
        status = "added"
    if not path.startswith(root + "/"):
        raise MetadataError(f"{path}: metadata must stay below the benchmark root")
    if len(path[len(root + "/") :].split("/")) != 2:
        raise MetadataError("Metadata must be inside one registered plugin directory")
    raw = content(pr["head"]["repo"]["full_name"], path, pr["head"]["sha"])
    old_raw = content(repository, path, pr["base"]["sha"]) if status != "added" else None
    was_v2 = old_raw is not None and is_v2(read_yaml(old_raw))
    if not is_v2(read_yaml(raw)):
        if was_v2:
            raise MetadataError("Metadata cannot be downgraded to a legacy schema")
        return findings
    after = load(raw, domain)
    if "benchmarks" not in after:
        raise MetadataError(
            f"{path}: a model document must be below the model root"
        )
    before = {}
    if was_v2:
        document = load(old_raw, domain)
        if "benchmarks" not in document:
            raise MetadataError(
                f"{path}: a metadata file cannot change its document kind"
            )
        before = document["benchmarks"]
    else:
        findings.append(
            {
                "path": path,
                "migration": "initial v2 publication requires a merged PR"
                if status == "added"
                else "legacy-to-v2 conversion requires a merged PR",
            }
        )
    added = [key for key in after["benchmarks"] if key not in before]
    if added:
        init = path.rsplit("/", 1)[0] + "/__init__.py"
        try:
            code = content(pr["head"]["repo"]["full_name"], init, pr["head"]["sha"])
        except HTTPError as exc:
            if exc.code != 404:
                raise
            code = ""
        except MetadataError:
            raise MetadataError(
                f"{init}: the benchmark registration is not a readable file"
                f" of at most {MAX_BYTES} bytes"
            ) from None
        registered = registered_identifiers(code)
        unregistered = [key for key in added if key not in registered]
        if unregistered:
            raise MetadataError(
                f"{path}: benchmarks not registered as literal benchmark_registry"
                f" keys in {init}: {', '.join(unregistered)}"
            )
    # An added entry with verified fields certifies itself; a maintainer decides.
    # A new or converted file gives the count only, so that a conversion PR
    # stays readable.
    for key in added:
        verified = verified_changes(
            after["benchmarks"][key], None, FIELD_SPECS, FIXED_PATHS
        )
        if verified:
            finding = {"path": path, "benchmark": key}
            if was_v2:
                finding["self_certified"] = verified
            else:
                finding["self_certified_count"] = len(verified)
            findings.append(finding)
    for key, entry in before.items():
        if key in after["benchmarks"]:
            changed = verified_changes(
                entry, after["benchmarks"][key], FIELD_SPECS, FIXED_PATHS
            )
            if changed:
                findings.append(
                    {"path": path, "benchmark": key, "protected_fields": changed}
                )
        else:
            verified = verified_changes(entry, None, FIELD_SPECS, FIXED_PATHS)
            if verified:
                findings.append(
                    {"path": path, "benchmark": key, "removed_benchmark": verified}
                )
    warnings = vocabulary_warnings(after)
    if warnings:
        findings.append({"path": path, "vocabulary_warnings": warnings})
    findings.append(
        {"path": path, "benchmarks": list(after["benchmarks"]), "status": "valid"}
    )
    return findings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--head-sha")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument(
        "--benchmark-root",
        help="Check metadata.yaml files below this root with the benchmark rules",
    )
    args = parser.parse_args()
    findings = check_pr(
        args.repository,
        args.pr,
        args.domain,
        args.model_root,
        args.head_sha,
        benchmark_root=args.benchmark_root,
    )
    print(json.dumps(findings, indent=2))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as stream:
            stream.write(
                ("Metadata" if args.benchmark_root else "Model metadata")
                + " v2 validation passed.\n\n"
            )
            stream.write("Open-PR data has not been published to the live database.\n")


if __name__ == "__main__":
    main()
