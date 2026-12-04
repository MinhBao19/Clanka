FROM node:22-bookworm-slim

WORKDIR /workspace/studio

COPY studio/package*.json ./

RUN if [ -f package-lock.json ]; then \
        npm ci; \
    else \
        npm install; \
    fi

EXPOSE 8080

CMD ["npm", "run", "dev"]
