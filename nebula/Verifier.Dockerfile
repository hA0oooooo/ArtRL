FROM python:3.12-slim
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
RUN python -m pip install --no-cache-dir pytest==8.4.2 pytest-json-ctrf==0.6.5 numpy==1.26.4 scipy==1.15.3 pandas==2.2.3 pyarrow==17.0.0 chardet==5.2.0 && \
    mkdir -p /opt/tmax-verifier/bin /logs/verifier /tests /app/output && \
    ln -s /usr/local/bin/python /opt/tmax-verifier/bin/python && \
    python -c "import importlib.metadata as m;print(' '.join('-p '+e.value for e in m.entry_points(group='pytest11')))" > /opt/tmax-verifier/pytest-plugin-args && \
    echo 'import sys,os; sys.path.append(os.getcwd())' > /usr/local/lib/python3.12/site-packages/zz_workspace.pth
RUN ln -s /usr/local/bin/python /usr/bin/python3 && ln -s /usr/local/bin/python /usr/bin/python3.12
