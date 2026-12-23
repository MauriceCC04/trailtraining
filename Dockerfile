# The hosted web app. The CLI doesn't need Docker: pip install -e .
FROM python:3.13-slim AS build
WORKDIR /src
RUN python -m venv /venv
COPY pyproject.toml README.md ./
COPY src ./src
RUN /venv/bin/pip install --no-cache-dir ".[web]"

FROM python:3.13-slim
# The worker sets TZ, which needs the system's time zone files; the base image has them.
RUN test -f /usr/share/zoneinfo/Europe/Rome \
    && useradd --system --uid 10001 --no-create-home app
COPY --from=build /venv /venv
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8080
USER app
EXPOSE 8080
# No access log: the sign-in callback's address contains a one-time code.
CMD ["sh", "-c", "exec uvicorn --factory trailtraining.hosted.app:create_app --host 0.0.0.0 --port \"$PORT\" --no-access-log --no-server-header --timeout-graceful-shutdown 5"]
