REPO="${PBS_O_WORKDIR:-$(pwd)}"
VENV="${TANKYU_VENV:-/work/hp260130/u55002/.pyenv/versions/tankyu-jaxmarl}"
[ -f "${VENV}/bin/activate" ] && . "${VENV}/bin/activate"
export PYTHONPATH="${REPO}:${PYTHONPATH}"
