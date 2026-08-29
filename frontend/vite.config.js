import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The API is proxied so the browser sees one origin and no CORS preflight in
// development. The backend also sets permissive CORS for the Vite port, so
// running them on separate origins works too.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
