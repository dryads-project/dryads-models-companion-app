import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
      '/ws': { target: 'ws://localhost:8000', ws: true },
      // Same contract as nginx.conf: presigned paths are signed for minio:9000.
      '/storage': {
        target: 'http://localhost:9000',
        rewrite: (path) => path.replace(/^\/storage/, ''),
        headers: { host: 'minio:9000' },
      },
    },
  },
})
