FROM caddy:2.11-builder AS builder
ENV GOPROXY=https://goproxy.cn,direct
RUN xcaddy build --with github.com/caddy-dns/ovh

FROM caddy:2.11
COPY --from=builder /usr/bin/caddy /usr/bin/caddy