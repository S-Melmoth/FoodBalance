FROM python:3.11-slim
RUN pip install --no-cache-dir sqlite-web==0.8.2
USER nobody
ENTRYPOINT ["sqlite_web", "--host", "0.0.0.0", "--port", "8080", "--no-browser", "--read-only"]
CMD ["/storage/foodbalance.sqlite3"]
