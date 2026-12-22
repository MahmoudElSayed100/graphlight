FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY backend backend
RUN pip install --no-cache-dir -e .
COPY corpus corpus
COPY data data
COPY --from=web /web/dist frontend/dist
EXPOSE 8000
CMD ["graphlight", "serve", "--host", "0.0.0.0"]
