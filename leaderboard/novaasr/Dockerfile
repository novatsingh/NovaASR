# Build FROM THE NovaASR repository root. The pin is the same evaluation
# environment used by the native TinyASR runner. No other ASR is invoked.
ARG BASE=cr.hf.co/hf-audio/open-asr-leaderboard-tinyasr:20261222
FROM gcc:12.5.0-bookworm AS native
WORKDIR /build
COPY src ./src
COPY build.sh .
RUN sh build.sh cuda && sh build.sh cpu
FROM ${BASE}
WORKDIR /app
COPY --from=native /build/build/novaasr* /opt/novaasr/
COPY leaderboard/novaasr/run_eval.py leaderboard/novaasr/novaasr_runtime.py ./
ENV PYTHONPATH=/app
RUN python -c "from normalizer import data_utils,entity_audio,voice_code_bench; from huggingface_hub import hf_hub_download"
ENTRYPOINT []
CMD ["python", "run_eval.py", "--help"]
