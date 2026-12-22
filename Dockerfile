# Local educational demo. Use compose.yaml to publish to loopback only.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --uid 10001 --create-home vitasense
COPY --chown=10001:10001 vitasense/ ./vitasense/
COPY --chown=10001:10001 dashboard/ ./dashboard/
COPY --chown=10001:10001 scripts/setup_demo.py ./scripts/setup_demo.py
RUN chown 10001:10001 /app
USER 10001
RUN python -B scripts/setup_demo.py
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2).close()"]
CMD ["python","-B","-m","vitasense.api","--container"]
