FROM python:3.13-slim AS base

FROM base AS build
WORKDIR /src
COPY pyproject.toml README.md constraints.txt ./
COPY grantmatch/*.py grantmatch/models.toml ./grantmatch/
RUN python -m venv /opt/agent && /opt/agent/bin/pip install --no-cache-dir -c constraints.txt .

FROM base
COPY --from=build /opt/agent /opt/agent
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
USER 10001:10001
ENTRYPOINT ["/opt/agent/bin/grantmatch"]
CMD ["--demo"]
