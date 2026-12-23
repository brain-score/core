"""
STIMULI MODULE - Stimulus set management for Brain-Score

PURPOSE:
--------
This module handles collections of experimental stimuli (images, videos, etc.)
used in Brain-Score benchmarks and model evaluation. It provides a pandas-based
container that links stimulus metadata with actual stimulus files.

KEY CLASSES:
-----------
- StimulusSet: A DataFrame-like container for stimulus collections
- StimulusSetLoader: Loads stimulus sets from CSV metadata + ZIP archives

CORE FUNCTIONALITY:
------------------
- Links stimulus metadata (labels, categories, etc.) with file paths
- Validates that all referenced stimulus files exist locally
- Handles legacy 'image_id' vs 'stimulus_id' naming conventions
- Integrates with Brain-Score's model interface for stimulus presentation

This replaces the full BrainIO stimuli module but maintains compatibility
with all existing Brain-Score stimulus sets and benchmarks.
"""

import logging
import os
from pathlib import Path

import pandas as pd

_logger = logging.getLogger(__name__)


def _text_as_object(table):
    """
    The table with each text column in the object dtype. pandas 3 reads and builds text columns in its string dtype,
    pandas 2 in the object dtype.
    """
    text = {name: object for name, dtype in table.dtypes.items() if isinstance(dtype, pd.StringDtype)}
    return table.astype(text) if text else table


class StimulusSet(pd.DataFrame):
    # http://pandas.pydata.org/pandas-docs/stable/development/extending.html#subclassing-pandas-data-structures
    _metadata = pd.DataFrame._metadata + ["identifier", "get_stimulus", 'get_loader_class', "stimulus_paths", "from_files"]

    @property
    def _constructor(self):
        return StimulusSet

    def get_stimulus(self, stimulus_id):
        return self.stimulus_paths[stimulus_id]

    @classmethod
    def get_loader_class(cls):
        return StimulusSetLoader

    @classmethod
    def from_files(cls, csv_path, dir_path, **kwargs):
        loader_class = cls.get_loader_class()
        loader = loader_class(
            cls=cls,
            csv_path=csv_path,
            stimuli_directory=dir_path,
            **kwargs,
        )
        return loader.load()


class StimulusSetLoader:
    """
    Loads a StimulusSet from a CSV file and a directory of stimuli.
    """
    def __init__(self, cls, csv_path, stimuli_directory):
        self.stimulus_set_class = cls
        self.csv_path = csv_path
        self.stimuli_directory = stimuli_directory

    def load(self):
        stimulus_set = _text_as_object(pd.read_csv(self.csv_path))
        self.correct_stimulus_id_name(stimulus_set)
        stimulus_set = self.stimulus_set_class(stimulus_set)
        stimulus_set.stimulus_paths = {row['stimulus_id']: Path(self.stimuli_directory) / row['filename']
                                       for _, row in stimulus_set.iterrows()}
        # make sure that all the stimulus files a loaded StimulusSet offers access to are actually available
        assert all(stimulus_path.is_file() for stimulus_path in stimulus_set.stimulus_paths.values())
        return stimulus_set

    @classmethod
    def correct_stimulus_id_name(cls, stimulus_set):
        if 'image_id' in stimulus_set and 'stimulus_id' not in stimulus_set:
            stimulus_set['stimulus_id'] = stimulus_set['image_id']
