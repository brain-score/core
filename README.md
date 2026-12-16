[![Build Status](https://app.travis-ci.com/brain-score/core.svg?token=vqt7d2yhhpLGwHsiTZvT&branch=main)](https://app.travis-ci.com/brain-score/core)
[![Documentation Status](https://readthedocs.org/projects/brain-score-core/badge/?version=latest)](https://brain-score-core.readthedocs.io/en/latest/?badge=latest)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](code_of_conduct.md) 

Brain-Score is a platform to evaluate computational models of mind and brain function on their match to behavioral and
neural measurements in domains such as vision and language. The intent of Brain-Score is to adopt many (ideally all) the
experimental benchmarks in the field for the purpose of model testing, falsification, and comparison. To that end,
Brain-Score turns experimental data into quantitative benchmarks that evaluate
subjects with compatible inputs, outputs and methods.

> **UMI integration:** `Subject` defines session interaction through
> `participate(session)`. `BrainScoreModel`, in the unified `brainscore`
> package, implements it with extraction and task helpers. Existing vision `BrainModel` and language `ArtificialSubject`
> plugins remain supported through adapters. See
> [the interface guide](docs/UMI_MIGRATION.md).

See the [Documentation](https://brain-score-core.readthedocs.io) for more details.

## Install

For the Unified Model Interface, `core`, `vision`, `language` and `unified` are installed together from their
checkouts: see [the install page of unified](https://github.com/KartikP/brainscore-unified/blob/unified-model-interface-v2/docs/guides/install.md).

Brain-Score is made by and for the community. To contribute,
please [send in a pull request](https://github.com/brain-score/core/pulls).

## Source layout

| Location | Contents |
| --- | --- |
| `contract.py`, `events.py`, `streaming.py` | `Subject`, `TaskContext`, event types, `StreamEvent`, `Session` |
| `io_catalog.py`, `responses.py`, `environment.py` | Channel catalog, answer forms, environment specifications |
| `compatibility.py`, `memory.py`, `preflight.py`, `score_metadata.py`, `score_status.py`, `legacy_facade.py`, `execution_plan.py` | Pre-flight, memory checks, score stamps, the legacy-benchmark facade |
| `streaming_helpers.py` | Session helpers: build a session, run a subject on it, read its outputs |
| `assembly_builder.py`, `text.py`, `time_axis.py` | Assembly builders, text and time helpers |
| `extraction_cache.py`, `environment_check.py`, `hf_compat.py` | Extraction cache, environment checks |
| `_sessions/`, `_evaluation/` | Internal: the session implementation and the measure record |

`BrainScoreModel` and the temporal analysis functions are in the unified
`brainscore` package, not in this repository.

Each module has one import path. Import from the names above, not from the
underscored folders.

## License

MIT license
