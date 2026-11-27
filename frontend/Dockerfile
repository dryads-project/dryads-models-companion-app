FROM node:20-alpine AS deps
WORKDIR /app
COPY package.json ./
RUN npm install

FROM deps AS source
COPY . .

# `docker build --target check .` runs lint + typecheck without producing an image.
FROM source AS check
RUN npm run lint && npm run typecheck

FROM source AS build
RUN npm run build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
