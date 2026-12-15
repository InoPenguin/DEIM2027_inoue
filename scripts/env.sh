# Common environment of every job script (sourced from the repository root). Python environment of the paper's runs:
# python 3.11, torch 2.10, numpy 1.26, scipy 1.12, matplotlib 3.10 (requirements.txt). Set TANKYU_VENV to the virtualenv
# to activate (default: the one of the paper's runs on Miyabi).
REPO="${PBS_O_WORKDIR:-$(pwd)}"
VENV="${TANKYU_VENV:-/work/hp260130/u55002/.pyenv/versions/tankyu-jaxmarl}"
[ -f "${VENV}/bin/activate" ] && . "${VENV}/bin/activate"
export PYTHONPATH="${REPO}:${PYTHONPATH}"
