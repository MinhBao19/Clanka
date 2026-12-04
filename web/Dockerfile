FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN chmod -R a+rX /app && mkdir -p /data && chown 65534:65534 /data
USER 65534:65534
CMD ["python", "server.py"]
