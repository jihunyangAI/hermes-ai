import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// 개발 시 /api 요청을 헤르메스 엔진(127.0.0.1:8765)으로 전달
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 6000 }, // Plotly 포함 (로컬 앱이라 용량 영향 작음)
  server: {
    host: '127.0.0.1',
    proxy: { '/api': 'http://127.0.0.1:8765' },
  },
})
