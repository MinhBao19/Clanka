import { mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const studio = createRequire(new URL("../RobotSim/studio/package.json", import.meta.url));
let esbuild;
try {
  esbuild = studio("esbuild");
} catch (error) {
  if (error.code !== "MODULE_NOT_FOUND") throw error;
  console.error("Install the Studio build tools with npm ci --prefix RobotSim/studio.");
  process.exit(1);
}
const sourceDir = dirname(fileURLToPath(import.meta.url));
const buildDir = join(sourceDir, "build");
const inputs = [["app.js", "js"], ["style.css", "css"]];
const assets = await Promise.all(inputs.map(async ([name, loader]) => {
  const source = await readFile(join(sourceDir, name), "utf8");
  const { code, warnings } = await esbuild.transform(source, {
    loader,
    sourcefile: name,
    minify: true,
    charset: "utf8",
    legalComments: "inline",
  });
  for (const warning of warnings) console.warn(`${name} — ${warning.text}`);
  return { name, code, originalBytes: Buffer.byteLength(source) };
}));

await mkdir(buildDir, { recursive: true });
const stagingDir = await mkdtemp(join(buildDir, ".minify-"));
try {
  await Promise.all(assets.map(({ name, code }) => writeFile(join(stagingDir, name), code)));
  for (const { name } of assets) {
    await rename(join(stagingDir, name), join(buildDir, name));
  }
} finally {
  await rm(stagingDir, { recursive: true, force: true });
}

for (const { name, code, originalBytes } of assets) {
  console.log(`${name} ${originalBytes} → ${Buffer.byteLength(code)} bytes`);
}
