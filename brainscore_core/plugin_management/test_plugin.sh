#!/bin/bash

PLUGIN_PATH=$1
PLUGIN_NAME=$2
PLUGIN_SETUP_PATH=$PLUGIN_PATH/setup.py
PLUGIN_REQUIREMENTS_PATH=$PLUGIN_PATH/requirements.txt
PLUGIN_TEST_PATH=$PLUGIN_PATH/test.py
SINGLE_TEST=$3
CONDA_ENV_PATH=$PLUGIN_PATH/environment.yml
LIBRARY_PATH=$4
GENERIC_TEST_PATH=$5

PYTHON_VERSION=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")

TRAVIS_PYTEST_SETTINGS=${PYTEST_SETTINGS:-"not requires_gpu and not memory_intense and not slow and not travis_slow"}
PYTEST_SETTINGS=${PYTEST_SETTINGS:-"not slow"}
PLUGIN_XML_FILE="$PLUGIN_NAME"_"$XML_FILE" # XML_FILE comes from Openmind environment

GENERIC_TEST_SUCCESS=0
PLUGIN_TEST_SUCCESS=0

cd "$LIBRARY_PATH" || exit 2
echo "$PLUGIN_NAME ($PLUGIN_PATH)"

### DEPENDENCIES
# The environment backend (conda or uv) and, for uv, the environment path are set by EnvironmentManager.
ENV_BACKEND=${BS_ENV_BACKEND:-conda}
ENV_PATH=${BS_ENV_PATH:-${BS_ENVS_DIR:-${TMPDIR:-/tmp}/brainscore_envs}/$PLUGIN_NAME}
echo "Setting up $ENV_BACKEND environment..."
if [ "$ENV_BACKEND" = "conda" ]; then
  eval "$(command conda 'shell.bash' 'hook' 2>/dev/null)"
fi

# Only ever delete a directory that is a virtual environment (contains pyvenv.cfg, and is not a symlink),
# so that a misconfigured path cannot remove anything else.
remove_venv() {
  if [ -d "$1" ] && [ ! -L "$1" ] && [ -f "$1/pyvenv.cfg" ]; then
    rm -rf "$1"
  fi
}

# Drop the per-plugin conda env + pip/conda caches on any exit path so CI hosts
# don't fill up after many plugin runs. Set BRAINSCORE_KEEP_PLUGIN_ENV=1 to skip
# (useful when debugging a failed plugin locally).
cleanup() {
    local rc=$?
    if [ -n "$BRAINSCORE_KEEP_PLUGIN_ENV" ]; then
        echo "=== cleanup skipped (BRAINSCORE_KEEP_PLUGIN_ENV set) ==="
        exit $rc
    fi
    echo "=== cleanup: removing $PLUGIN_NAME env + caches ==="
    if [ "$ENV_BACKEND" = "uv" ]; then
        deactivate 2>/dev/null || true
        remove_venv "$ENV_PATH"
        pip cache purge 2>/dev/null || true
    else
        conda deactivate 2>/dev/null || true
        conda env remove -n "$PLUGIN_NAME" -y 2>/dev/null || true
        pip cache purge 2>/dev/null || true
        conda clean -y --packages --tarballs --index-cache 2>/dev/null || true
    fi
    rm -rf /tmp/pip-* 2>/dev/null || true
    exit $rc
}
trap cleanup EXIT

if [ "$ENV_BACKEND" = "uv" ]; then
  remove_venv "$ENV_PATH"
  if [ -e "$ENV_PATH" ] || [ -L "$ENV_PATH" ]; then
    echo "Error: $ENV_PATH exists and is not a virtual environment; not overwriting it"
    exit 3
  fi
  uv venv "$ENV_PATH" --seed --python "$PYTHON_VERSION" || exit 3  # --seed installs pip
  source "$ENV_PATH/bin/activate" || exit 3
else
  conda create -n $PLUGIN_NAME python=$PYTHON_VERSION -y || exit 3
  conda activate $PLUGIN_NAME || exit 3
  conda install pip || exit 3
fi
pip install --upgrade pip setuptools || exit 3

python -m pip install -e ".[test]" --default-timeout=600 --retries=5 || exit 3  # install library requirements

if [ -f "$CONDA_ENV_PATH" ]; then
  if [ "$ENV_BACKEND" = "uv" ]; then
    echo "$CONDA_ENV_PATH requires the conda backend (BS_ENV_BACKEND=conda)"
    exit 3
  fi
  conda env update --file $CONDA_ENV_PATH || exit 3
fi
if [ -f "$PLUGIN_SETUP_PATH" ]; then
  pip install $PLUGIN_PATH --default-timeout=600 --retries=5 || exit 3
fi
if [ -f "$PLUGIN_REQUIREMENTS_PATH" ]; then
  pip install -r $PLUGIN_REQUIREMENTS_PATH --default-timeout=600 --retries=5 || exit 3
fi

pip install junitparser || exit 3

### RUN GENERIC TESTING
if [ "$GENERIC_TEST_PATH" != False ]; then
  if [ "${OPENMIND}" ]; then
    pytest -m "$PYTEST_SETTINGS" "-vv" $GENERIC_TEST_PATH "--plugin_directory" $PLUGIN_PATH "--log-cli-level=INFO" "--junitxml" $XML_FILE;
  else
    pytest -m "$PYTEST_SETTINGS" "-vv" $GENERIC_TEST_PATH "--plugin_directory" $PLUGIN_PATH "--log-cli-level=INFO";
  fi
  GENERIC_TEST_SUCCESS=$?
fi

### RUN TESTING
if [ "$SINGLE_TEST" != False ]; then
  echo "Running ${SINGLE_TEST}"
  pytest -m "$PYTEST_SETTINGS" "-vv" $PLUGIN_TEST_PATH "-k" $SINGLE_TEST "--log-cli-level=INFO"
  PLUGIN_TEST_SUCCESS=$?
else
  if [ "${TRAVIS}" ]; then
    if [ "$PRIVATE_ACCESS" = 1 ]; then
      pytest -m "private_access and $TRAVIS_PYTEST_SETTINGS" $PLUGIN_TEST_PATH;
    elif [ "$PRIVATE_ACCESS" != 1 ]; then 
      pytest -m "not private_access and $TRAVIS_PYTEST_SETTINGS" $PLUGIN_TEST_PATH;
    fi
  else
    pytest -m "$PYTEST_SETTINGS" $PLUGIN_TEST_PATH "--junitxml" $PLUGIN_XML_FILE "-s" "-o log_cli=true";
  fi 
  PLUGIN_TEST_SUCCESS=$?
  if [ "${OPENMIND}" ]; then
    junitparser merge $XML_FILE $PLUGIN_XML_FILE $XML_FILE
    rm $PLUGIN_XML_FILE
  fi
fi

(($GENERIC_TEST_SUCCESS == 0)) && echo "Generic tests succeeded" || echo "Generic tests failed, return code $GENERIC_TEST_SUCCESS"
(($PLUGIN_TEST_SUCCESS == 0 || $PLUGIN_TEST_SUCCESS == 5)) && echo "Plugin-specific tests succeeded" || echo "Plugin-specific tests failed, return code $PLUGIN_TEST_SUCCESS"

if [ $GENERIC_TEST_SUCCESS -ne 0 ]; then
  exit "$GENERIC_TEST_SUCCESS"
fi

exit "$PLUGIN_TEST_SUCCESS"
