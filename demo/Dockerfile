FROM gcc:12.5.0-bookworm AS compile
WORKDIR /work
COPY src/ src/
COPY build.sh .
RUN sh build.sh cpu
FROM python:3.12-slim-bookworm
RUN useradd -m -u 1000 app
WORKDIR /app
COPY --from=compile /work/build/novaasr ./build/novaasr
COPY server.py index.html novaasr-q8.bin ./
USER app
ENV HOST=0.0.0.0 PORT=7860 PYTHONDONTWRITEBYTECODE=1
EXPOSE 7860
CMD ["python","server.py"]
