FROM golang:1.26-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go test ./... && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /maia3 ./cmd/maia3

FROM scratch
COPY --from=build /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=build /maia3 /maia3
COPY LICENSE THIRD_PARTY_NOTICES /licenses/
WORKDIR /app
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/maia3"]
CMD ["serve", "-model", "/models/maia3-5m.pt"]
