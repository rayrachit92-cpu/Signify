import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  assetsInclude: ['**/*.wasm', '**/*.task'],
  server: {
    port: 5173,
    host: '0.0.0.0',
    proxy: {
      '/predict-sequence': 'http://127.0.0.1:8000',
      '/api': 'http://127.0.0.1:8000',
      '/health': 'http://127.0.0.1:8000',
      '/vocabulary': 'http://127.0.0.1:8000',
      '/model-info': 'http://127.0.0.1:8000',
    },
  },
});
