// Usage: node build.mjs [srcDir] [outFile]   (needs: npm i three esbuild @fontsource/<font> ...)
import { build } from 'esbuild';
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';

const [src = 'src', out = 'geometry-aware-pushing-lecture.html'] = process.argv.slice(2);
// [CSS family name, @fontsource package, weights]
const FONTS = [['Schibsted Grotesk', 'schibsted-grotesk', [400, 600, 800]], ['IBM Plex Mono', 'ibm-plex-mono', [400, 500]]];

const fontCss = FONTS.flatMap(([family, pkg, weights]) => weights.map(w => {
  const b64 = readFileSync(`node_modules/@fontsource/${pkg}/files/${pkg}-latin-${w}-normal.woff2`).toString('base64');
  return `@font-face{font-family:"${family}";font-weight:${w};font-display:swap;src:url(data:font/woff2;base64,${b64}) format("woff2")}`;
})).join('\n');

const js = (await build({ entryPoints: [join(src, 'main.js')], bundle: true, minify: true, format: 'iife', target: 'es2020', write: false }))
  .outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
const css = readFileSync(join(src, 'styles.css'), 'utf8');

// function replacers so "$&" etc. inside minified code is not treated as a pattern
let html = readFileSync(join(src, 'index.html'), 'utf8')
  .replace('/*FONTS*/', () => fontCss).replace('/*CSS*/', () => css).replace('/*JS*/', () => js);
// Rollout videos: <!--IFVIDEO name--> ... <!--/IFVIDEO--> stays only if media/name.mp4 exists, embedded.
const dropped = [];
html = html.replace(/<!--IFVIDEO (\w+)-->([\s\S]*?)<!--\/IFVIDEO-->/g, (_, name, block) => {
  const file = `media/${name}.mp4`;
  if (!existsSync(file)) { dropped.push(name); return ''; }
  return block.replace(`VIDEO:${name}`, () => `data:video/mp4;base64,${readFileSync(file).toString('base64')}`);
});
if (dropped.length) console.log(`videos not available yet, sections left out: ${dropped.join(', ')}`);
mkdirSync(dirname(out) || '.', { recursive: true });
writeFileSync(out, html);
console.log(`${out}: ${(html.length / 1024).toFixed(0)} KB, external refs: ${(html.match(/(src|href)="https?:/g) || []).length}`);
