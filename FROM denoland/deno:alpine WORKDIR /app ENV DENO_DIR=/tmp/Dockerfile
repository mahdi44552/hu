FROM denoland/deno:alpine
WORKDIR /app
ENV DENO_DIR=/tmp/deno
COPY server.ts .
EXPOSE 10000
CMD ["run", "--allow-net", "--allow-env", "server.ts"]
