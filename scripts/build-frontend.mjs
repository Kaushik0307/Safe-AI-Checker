import { cp, writeFile } from "node:fs/promises";

const origin = new URL(process.env.GROUNDCHECK_API_ORIGIN || "http://127.0.0.1:8001");
if (process.env.VERCEL && !process.env.GROUNDCHECK_API_ORIGIN) {
  throw new Error("Set GROUNDCHECK_API_ORIGIN to the Render service origin.");
}
if (origin.pathname !== "/" || origin.search || origin.hash || origin.username || origin.password) {
  throw new Error("GROUNDCHECK_API_ORIGIN must contain only a scheme, hostname, and optional port.");
}
if (origin.protocol !== "https:" && (process.env.VERCEL || origin.origin !== "http://127.0.0.1:8001")) {
  throw new Error("Use an HTTPS API origin for a hosted build.");
}
await cp("frontend", "dist", { recursive: true });
await writeFile("dist/runtime-config.js", `window.GROUNDCHECK_API_ORIGIN = ${JSON.stringify(origin.origin)};\n`);
