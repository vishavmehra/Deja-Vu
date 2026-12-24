import js from "@eslint/js";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["dist"] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ["src/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [
        { group: ["gsap*", "three*"], message: "not approved" },
        { group: ["@sentry/*", "posthog*"], message: "no telemetry" }
      ]}],
      "no-restricted-syntax": ["error", {
        selector: "Property[key.name='method'][value.value=/^(PUT|PATCH|DELETE)$/]",
        message: "the console is read-only"
      }]
    }
  },
  {
    // The public check form must never pull in console code (it holds the console key).
    files: ["src/check/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [
        { group: ["**/console/**"], message: "the check form must not import console code" }
      ]}]
    }
  }
);
