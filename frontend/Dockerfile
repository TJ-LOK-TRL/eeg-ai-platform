# Dev-server image for docker-compose: serves the app with Vite (HMR, no
# production build). VITE_API_BASE_URL is read from the container's
# environment when the dev server starts, so compose sets it there.
FROM node:18-alpine

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

EXPOSE 5173

CMD ["npx", "vite", "--host", "0.0.0.0", "--port", "5173"]
