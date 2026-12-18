FROM rust:1-bookworm AS build
WORKDIR /app
COPY . .
RUN cargo build --release
FROM debian:bookworm-slim
COPY --from=build /app/target/release/hal10000 /usr/local/bin/hal
RUN mkdir /data && chown 10001 /data
USER 10001
ENV HAL_STATE=/data/state.json
EXPOSE 8080
CMD ["hal"]
