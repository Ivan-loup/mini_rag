import { defineConfig } from "vitest/config";

// En développement (npm run dev), Vite relaie /ask et /health vers l'API FastAPI.
// En production, FastAPI sert lui-même le build sous /ui : même origine, pas de CORS.
const API = process.env.MINI_RAG_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  base: "/ui/",
  server: { proxy: { "/ask": API, "/health": API } },
  test: { environment: "jsdom" },
});
