import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const app = "http://127.0.0.1:7860"; // `python -m triagecrew.serve`, for `npm run dev`

export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/triagecrew/web_dist", emptyOutDir: true },
  server: { proxy: { "/api": app, "/session": app } },
});
