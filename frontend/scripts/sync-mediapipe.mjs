import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const srcWasm = path.join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const dstWasm = path.join(root, 'public', 'mediapipe', 'wasm');

if (fs.existsSync(srcWasm)) {
  fs.mkdirSync(dstWasm, { recursive: true });
  for (const file of fs.readdirSync(srcWasm)) {
    fs.copyFileSync(path.join(srcWasm, file), path.join(dstWasm, file));
  }
  console.log('[sync-mediapipe] Copied WASM assets to public/mediapipe/wasm');
}
