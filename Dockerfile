FROM python:3.12-slim

ARG USERNAME=modeler
ARG USER_UID=1100
ARG USER_GID=1100
RUN groupadd --gid $USER_GID $USERNAME \
 && useradd --uid $USER_UID --gid $USER_GID --shell /bin/bash --create-home $USERNAME

# floatcsep IO interface
RUN mkdir -p /app/input /app/forecasts && chown -R $USERNAME:$USERNAME /app

USER $USERNAME
WORKDIR /app

ENV VIRTUAL_ENV=/app/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV PYTHONUNBUFFERED=1

RUN python3 -m venv $VIRTUAL_ENV

COPY --chown=$USERNAME:$USERNAME pyproject.toml README.md ./
COPY --chown=$USERNAME:$USERNAME step/ step/
COPY --chown=$USERNAME:$USERNAME data/ data/
RUN pip install --no-cache-dir .

ENTRYPOINT ["run"]
