# Build with the repository as context. The parent supplies the CUDA 13 toolkit,
# Linux x86_64, uv, git, jq, the Codex CLI, rockcli, OpenSSH and the Docker CLI.
ARG ART_CUDA_BASE
FROM ${ART_CUDA_BASE}
ENV TRL_VENV=/opt/artrl/venv UV_PROJECT_ENVIRONMENT=/opt/artrl/venv
COPY tmax/runbook/pyproject.toml tmax/runbook/uv.lock /opt/artrl/recipe/
COPY nebula/install_recipe.sh /opt/artrl/
RUN bash /opt/artrl/install_recipe.sh /opt/artrl/recipe
ENV PATH="/opt/artrl/venv/bin:${PATH}"
RUN python -c 'import torch, vllm, torchstore, monarch; assert torch.version.cuda.startswith("13.")' && \
    command -v rockcli && command -v codex && command -v docker && command -v jq && command -v ssh
