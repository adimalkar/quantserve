FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY quantserve ./quantserve

RUN pip install --no-cache-dir . \
    && useradd --create-home --shell /usr/sbin/nologin quantserve \
    && mkdir -p /data \
    && chown -R quantserve:quantserve /app /data

USER quantserve
WORKDIR /data

EXPOSE 8080

ENTRYPOINT ["quantserve", "--host", "0.0.0.0", "--no-open"]
CMD ["--port", "8080"]
