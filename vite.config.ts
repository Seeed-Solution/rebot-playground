import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    outDir: 'dist',
    assetsInlineLimit: 0,
    target: 'es2022',
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/three/')) {
            if (id.endsWith('/build/three.core.js')) {
              return 'three-core';
            }
            return 'three-renderer';
          }
        },
      },
    },
  },
  worker: {
    format: 'es',
  },
  server: {
    port: 5173,
  },
  test: {
    pool: 'forks',
    poolOptions: {
      forks: {
        execArgv: ['--experimental-vm-modules'],
      },
    },
  },
});
