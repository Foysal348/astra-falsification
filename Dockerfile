# Exact environment of the deciding run (kaggle_runs/run2/versions.json)
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.4.3 cvxpy==1.8.1 scs==3.3.1 clarabel==0.11.1 osqp==1.1.3 scipy==1.17.1 networkx==3.6.1
WORKDIR /work
COPY falsify/ falsify/
# The script clones the authors repository at the pinned commit and installs the remaining packages itself
CMD ["python", "falsify/astra_bench.py"]
