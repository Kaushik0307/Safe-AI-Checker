import { cp, readFile, writeFile } from "node:fs/promises";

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
if (!/^[a-z0-9.:[\]-]+$/i.test(origin.host)) {
  throw new Error("GROUNDCHECK_API_ORIGIN must use a valid hostname or IP address.");
}
await cp("frontend", "dist", { recursive: true });
const index = await readFile("frontend/index.html", "utf8");
const connectionPolicy = "connect-src 'self'";
if (!index.includes(connectionPolicy + ";")) throw new Error("The frontend is missing its connection policy.");
await writeFile("dist/index.html", index.replace(connectionPolicy + ";", `${connectionPolicy} ${origin.origin};`));
await writeFile("dist/runtime-config.js", `window.GROUNDCHECK_API_ORIGIN = ${JSON.stringify(origin.origin)};\n`);
