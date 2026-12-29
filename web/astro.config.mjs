import { defineConfig } from "astro/config";

const base = process.env.SITE_BASE || "/";

export default defineConfig({
  base,
  outDir: "dist",
  build: {
    format: "directory",
  },
});
