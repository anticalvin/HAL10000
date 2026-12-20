FROM rust:1-bookworm AS build
WORKDIR /app
COPY . .
RUN cargo build --release
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/hal-game && /opt/hal-game/bin/pip install vizdoom==1.2.4 numpy==1.26.4
ENV PATH=/opt/hal-game/bin:$PATH
COPY research/doom_live.py research/doom_probe.py /opt/hal-game/
ENV HAL_DOOM_SCRIPT=/opt/hal-game/doom_live.py
COPY --from=build /app/target/release/hal10000 /usr/local/bin/hal
RUN mkdir /data && chown 10001 /data
USER 10001
ENV HAL_STATE=/data/state.json
EXPOSE 8080
CMD ["hal"]
