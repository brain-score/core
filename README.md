[![Build Status](https://app.travis-ci.com/brain-score/core.svg?token=vqt7d2yhhpLGwHsiTZvT&branch=main)](https://app.travis-ci.com/brain-score/core)
[![Documentation Status](https://readthedocs.org/projects/brain-score-core/badge/?version=latest)](https://brain-score-core.readthedocs.io/en/latest/?badge=latest)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](code_of_conduct.md) 

Brain-Score is a platform to evaluate computational models of mind and brain function on their match to behavioral and
neural measurements in domains such as vision and language. The intent of Brain-Score is to adopt many (ideally all) the
experimental benchmarks in the field for the purpose of model testing, falsification, and comparison. To that end,
Brain-Score operationalizes experimental data into quantitative benchmarks that any model candidate following
the `BrainModel` interface can be scored on.

See the [Documentation](https://brain-score-core.readthedocs.io) for more details.

Brain-Score is made by and for the community. To contribute,
please [send in a pull request](https://github.com/brain-score/core/pulls).

## Shared metadata contract

`brainscore_core.metadata` contains the YAML contract, source policy, conversion,
and review checks used by the website and domain workflows. It is included in
the normal core distribution; no separate metadata package needs publishing.
Importing metadata does not load core's scoring modules. Existing imports of
`Metric`, `Score`, and `Benchmark` remain supported and load on demand.

```sh
python -m pip install .
python -m brainscore_core.metadata.cli --help
python -m brainscore_core.metadata.review --help
python -m unittest discover -s tests/test_metadata -v
```

Consumers install core from a full approved Git commit SHA supplied through
`METADATA_CORE_REF`. Merge the core changes before configuring that pin in the
website build and domain workflows. Keep metadata publication disabled until
database migrations, review protections, and the dev rehearsal are complete.

## Development

```sh
uv sync && uv run pytest          # with uv
python -m pip install -e ".[test]" && pytest   # with pip / conda
```

## License

MIT license
