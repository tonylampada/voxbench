FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential ca-certificates curl
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.1
WORKDIR /src
RUN git init && git fetch --depth 1 https://github.com/Zyphra/ZONOS3-Mini.git 77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74 && \
    git checkout FETCH_HEAD && git submodule update --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm
ARG CUDA_ARCH=89
RUN cmake -S servers/ggml -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8 --target zonos3-server

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ffmpeg curl ca-certificates libgomp1 && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /venv
ENV PATH=/venv/bin:$PATH
RUN pip install --no-cache-dir fastapi==0.168.0 httpx==0.29.0 numpy==2.4.6 uvicorn==0.56.0
WORKDIR /models
COPY engines/zonos3-mini/sha256sums .
RUN for f in backbone-ptq spk-encoder zac-keep2; do \
    curl --retry 3 -fsSLO https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/2921b8821772b0bd10a04456863d21abf9d2f283/gguf/$f.gguf || exit 1; \
    done && sha256sum -c sha256sums
COPY --from=build /src/build/zonos3-server /usr/local/bin/
COPY --from=build /src/LICENSE /src/NOTICE /usr/share/doc/zonos3/
COPY --from=build /src/third_party/licenses /usr/share/doc/zonos3/third_party/licenses
WORKDIR /app
COPY engines/zonos3-mini/server.py .
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8877"]
