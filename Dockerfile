FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ clang cmake ninja-build python3 nlohmann-json3-dev graphviz \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY . /workspace
RUN chmod +x scripts/reproduce.sh && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
CMD ["./scripts/reproduce.sh"]