import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Two entry points so the public check form ships none of the console code.
export default defineConfig({
  plugins: [react()],
  build: { rollupOptions: { input: { console: "index.html", check: "check.html" } } },
});
