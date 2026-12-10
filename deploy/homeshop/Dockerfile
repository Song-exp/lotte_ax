FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY homeshop_runtime /app/homeshop_runtime
COPY dashboard/md-promo-site/dist /app/dashboard/md-promo-site/dist
COPY deploy/homeshop/check.py /app/deploy/homeshop/check.py
RUN python -m homeshop_runtime.lookup dashboard/md-promo-site/dist/plan-lookup-data.js
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).close()"]
CMD ["python", "-m", "homeshop_runtime.server", "--host", "0.0.0.0", "--port", "8000"]
