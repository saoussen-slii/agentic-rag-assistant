# Docker image of the application, built and run by Hugging Face Spaces.
# Docs: https://huggingface.co/docs/hub/spaces-sdks-docker
#
# Build and run locally:
#   docker build -t agentic-rag-assistant .
#   docker run -p 7860:7860 agentic-rag-assistant
# then open http://localhost:7860

FROM python:3.13-slim

# Print logs immediately, do not write .pyc files, do not keep pip's download cache.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Spaces run the app as a user with id 1000, not as root.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

# 1. Dependencies. PyTorch comes first, from its CPU-only index: the default
# Linux build includes GPU libraries (several GB) that a CPU Space cannot use.
# The torch line of requirements.txt is then already satisfied.
COPY --chown=user requirements.txt .
RUN pip install --user --upgrade pip \
    && pip install --user torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --user -r requirements.txt

# 2. Models, downloaded at build time so the app starts quickly, even after the
# Space wakes up from sleep. Only the settings file is copied first: changing
# the rest of the code does not download the models again.
COPY --chown=user agentic_rag/__init__.py agentic_rag/config.py agentic_rag/
COPY --chown=user scripts/download_models.py scripts/
RUN python scripts/download_models.py

# 3. Application code.
COPY --chown=user . .

# Spaces send the traffic to port 7860.
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
