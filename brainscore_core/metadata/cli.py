import argparse
from pathlib import Path
from .contract import load, MetadataError
from .policy import protected_changes, verified_changes


def kind(document):
    return "benchmarks" if "benchmarks" in document else "models"


def changes(base, document):
    """Protected changes of each entry of ``base``, by the rules of the document kind."""
    if kind(base) != kind(document):
        raise MetadataError("A metadata file cannot change its document kind")
    if kind(document) == "models":
        if set(base["models"]) != set(document["models"]):
            raise MetadataError(
                "Model additions/removals require the repository registration workflow"
            )
        return {
            key: protected_changes(value, document["models"][key])
            for key, value in base["models"].items()
        }
    from .benchmarks import FIELD_SPECS, FIXED_PATHS

    # The key set of a benchmark file may change; a removed entry has after None.
    return {
        key: verified_changes(
            value, document["benchmarks"].get(key), FIELD_SPECS, FIXED_PATHS
        )
        for key, value in base["benchmarks"].items()
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate model or benchmark metadata without importing plugin code or connecting to a database."
    )
    parser.add_argument("path", type=Path)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    try:
        document = load(args.path.read_text(), args.domain)
        if args.base:
            base = load(args.base.read_text(), args.domain)
            protected = changes(base, document)
            if any(protected.values()):
                raise MetadataError(
                    f"Protected changes require explicit maintainer review: {protected}"
                )
    except (MetadataError, OSError) as exc:
        parser.error(str(exc))
    print("Metadata is valid.")


if __name__ == "__main__":
    main()
