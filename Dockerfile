FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential pkg-config libomp-dev clang-format clang-tidy uncrustify ca-certificates \
    libarchive-dev libcriterion-dev libcurl4-openssl-dev libfftw3-dev libgdal-dev libgeos-dev \
    libjpeg62-turbo-dev libjson-c-dev liblapacke-dev libmicrohttpd-dev \
    libpng-dev libsqlite3-dev libssl-dev libvlfeat-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src

FROM toolchain AS build
COPY Makefile .clang-tidy .clang-format .uncrustify.cfg ./
COPY src src
COPY tests tests
RUN make -j4 check && make -j4

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
LABEL org.opencontainers.image.source="https://github.com/caunt/USGS-Maps"
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libarchive13t64 libcurl4t64 libfftw3-single3 libgdal36 libgomp1 \
    libjpeg62-turbo libjson-c5 liblapacke libmicrohttpd12t64 libpng16-16t64 \
    libsqlite3-0 libvlfeat1t64 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/usgs-maps /usr/local/bin/
WORKDIR /data
ENV OMP_WAIT_POLICY=PASSIVE
EXPOSE 26603
ENTRYPOINT ["usgs-maps"]
