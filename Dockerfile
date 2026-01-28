# OpenClassrooms - Projet 14
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    OMP_NUM_THREADS=4 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="/app:${PYTHONPATH}"

# System dependencies
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv git wget unzip nano \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip3 install --upgrade pip

# Install Jupyter and system tools
RUN pip3 install \
    ipykernel \
    ipywidgets \
    jupyterlab \
    jupyterlab-widgets \
    notebook \
    spacy

# Install PyTorch for CUDA 12.1
RUN pip3 install torch --index-url https://download.pytorch.org/whl/cu121

# Copy full project
COPY . /app

WORKDIR /app

# Install project dependencies
RUN pip3 install .

# Install spaCy models
RUN python3 -m spacy download en_core_web_sm && \
    python3 -m spacy download fr_core_news_sm

# Expose Jupyter port
EXPOSE 7860

# CMD ["python3", "-m", "jupyterlab", "--ip=0.0.0.0", "--port=7860", "--allow-root", "--no-browser", "--ServerApp.token=''", "--ServerApp.allow_origin='*'", "--ServerApp.allow_remote_access=True"]

# Commande de démarrage : API FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]