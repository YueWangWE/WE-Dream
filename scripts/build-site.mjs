#!/usr/bin/env node
// Compile the production entry points without copying or rewriting media.
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdtemp, mkdir, readFile, writeFile, rename, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { renderPageMetadata, renderSitemap } from './page-metadata.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const esbuildVersion = '0.25.12';
// Keep this order aligned with the source preview's stylesheet cascade.
const styleSources = [
  'styles.css',
  'modules/hero-wall.css',
  'modules/demo-deck.css',
  'modules/stage-player.css',
  'modules/skill-mix.css',
  'modules/method-figure.css',
  'modules/method-layout.css',
  'modules/dataset-films.css',
  'modules/results-explorer.css',
  'modules/scroll-reveal.css',
  'modules/page-layout.css',
];
const hash = bytes => createHash('sha256').update(bytes).digest('hex').slice(0, 12);
const args = process.argv.slice(2);
if (args.includes('--help')) {
  console.log('Usage: node scripts/build-site.mjs [--check]\n\nBuild hashed JS/CSS bundles and synchronize static page metadata in index.html.\n--check compiles in a temporary directory and fails if the checked-in build is stale.\nRequires Node.js 18+ and npm; the pinned esbuild is cached by npm.');
  process.exit(0);
}
if (args.some(arg => arg !== '--check')) {
  console.error('Unknown option. Use --help for usage.');
  process.exit(2);
}
const check = args.includes('--check');

function compile(args, input) {
  const result = spawnSync(process.platform === 'win32' ? 'npm.cmd' : 'npm', [
    'exec', '--yes', `--package=esbuild@${esbuildVersion}`, '--', 'esbuild', ...args,
    '--log-level=warning',
  ], { cwd: root, input, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 });
  if (result.stderr) process.stderr.write(result.stderr);
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`esbuild failed (exit ${result.status}).`);
}

function replaceEntry(html, kind, name) {
  // Match the entry URL inside its HTML tag only. Never replace version strings
  // across the document: the hero atlas includes an embedded base64 image.
  const pattern = kind === 'js'
    ? /(<script\b[^>]*\bsrc=["'])(?:\.\/)?app\.bundle\.[a-f0-9]+\.js(?:\?[^"'<>]*)?(["'][^>]*>)/g
    : /(<link\b[^>]*\bhref=["'])(?:\.\/)?styles\.bundle\.[a-f0-9]+\.css(?:\?[^"'<>]*)?(["'][^>]*>)/g;
  let count = 0;
  const next = html.replace(pattern, (_, before, after) => {
    count++;
    return before + name + after;
  });
  if (count !== 1) throw new Error(`Expected one production ${kind} entry in index.html; found ${count}.`);
  return next;
}

async function main() {
  const htmlPath = join(root, 'index.html');
  const originalHTML = await readFile(htmlPath, 'utf8');
  const siteConfig = JSON.parse(await readFile(join(root, 'data/site.json'), 'utf8'));
  const metadataHTML = renderPageMetadata(originalHTML, siteConfig);
  // The sitemap names the page, its cover and the project video; it follows the same sources.
  const sitemap = renderSitemap(originalHTML, siteConfig);
  await readFile(join(root, siteConfig.socialImage.path));
  // Validate the entry structure before invoking the bundler.
  replaceEntry(originalHTML, 'js', 'app.bundle.placeholder.js');
  replaceEntry(originalHTML, 'css', 'styles.bundle.placeholder.css');
  const temporary = await mkdtemp(join(tmpdir(), 'we-dream-build-'));
  const pendingHTML = join(root, `.index.build-${process.pid}.tmp`);
  try {
    const jsDirectory = join(temporary, 'js');
    const jsPath = join(jsDirectory, 'app.js');
    const cssPath = join(temporary, 'styles.css');
    const jsMetaPath = join(temporary, 'js-meta.json');
    const cssMetaPath = join(temporary, 'css-meta.json');
    // Keep the opening wall small. Section renderers and the HLS library
    // are separate hashed chunks, requested only when needed.
    compile([
      'app.js', '--bundle', '--splitting', '--minify', '--format=esm', '--platform=browser',
      '--chunk-names=chunks/[name]-[hash]',
      '--target=es2020', '--legal-comments=inline',
      `--outdir=${jsDirectory}`, `--metafile=${jsMetaPath}`,
    ]);
    // File loaders make esbuild rebase font URLs correctly. It emits temporary
    // copies which we verify against existing assets and then discard.
    compile([
      '--bundle', '--minify', '--loader=css', '--sourcefile=site-entry.css',
      '--loader:.woff2=file', '--loader:.woff=file', '--loader:.ttf=file',
      '--asset-names=[dir]/[name]', '--outbase=.', '--legal-comments=inline',
      `--outfile=${cssPath}`, `--metafile=${cssMetaPath}`,
    ], styleSources.map(file => `@import "./${file}";`).join('\n'));
    const jsMeta = JSON.parse(await readFile(jsMetaPath, 'utf8'));
    const cssMeta = JSON.parse(await readFile(cssMetaPath, 'utf8'));
    for (const [outputPath, output] of Object.entries(jsMeta.outputs)) {
      for (const dependency of output.imports) {
        if (dependency.external || !jsMeta.outputs[dependency.path]) {
          throw new Error(`Unresolved production chunk: ${outputPath} -> ${dependency.path}`);
        }
      }
    }
    for (const [output, details] of Object.entries(cssMeta.outputs)) {
      if (details.imports.some(item => item.external)) {
        throw new Error('CSS has an external dependency; keep production styles and fonts local.');
      }
      const outputPath = resolve(root, output);
      if (outputPath === cssPath) continue;
      const asset = relative(temporary, outputPath);
      if (isAbsolute(asset) || asset.startsWith('..')) throw new Error(`Unexpected asset output: ${asset}`);
      const [built, existing] = await Promise.all([
        readFile(outputPath), readFile(join(root, asset)),
      ]);
      if (!built.equals(existing)) throw new Error(`Bundled asset differs from source: ${asset}`);
    }
    const js = await readFile(jsPath);
    const css = await readFile(cssPath);
    const outputs = [
      { name: `app.bundle.${hash(js)}.js`, bytes: js, kind: 'js' },
      { name: `styles.bundle.${hash(css)}.css`, bytes: css, kind: 'css' },
    ];
    for (const outputPath of Object.keys(jsMeta.outputs)) {
      if (resolve(outputPath) === jsPath) continue;
      const name = relative(jsDirectory, resolve(outputPath));
      if (isAbsolute(name) || name.startsWith('..')) throw new Error(`Unexpected JS output: ${name}`);
      outputs.push({ name, bytes: await readFile(outputPath), kind: 'chunk' });
    }
    let nextHTML = metadataHTML;
    for (const output of outputs) if (output.kind !== 'chunk') nextHTML = replaceEntry(nextHTML, output.kind, output.name);
    // The entry's static imports hold the opening wall. Announce them in the
    // document so they download alongside the entry instead of after it parses.
    const entryKey = Object.keys(jsMeta.outputs).find(key => resolve(key) === jsPath);
    const entryChunks = new Set();
    (function collect(key) {
      for (const dependency of jsMeta.outputs[key].imports) {
        if (dependency.kind !== 'import-statement' || entryChunks.has(dependency.path)) continue;
        entryChunks.add(dependency.path);
        collect(dependency.path);
      }
    })(entryKey);
    const chunkLinks = [...entryChunks].map(key => relative(jsDirectory, resolve(key)).split('\\').join('/')).sort()
      .map(name => `  <link rel="modulepreload" href="${name}">\n`).join('');
    let chunkBlocks = 0;
    nextHTML = nextHTML.replace(/(  <!-- ENTRY_CHUNKS_START -->\n)[\s\S]*?(  <!-- ENTRY_CHUNKS_END -->)/g, (_, start, end) => {
      chunkBlocks++;
      return start + chunkLinks + end;
    });
    if (chunkBlocks !== 1) throw new Error(`Expected one ENTRY_CHUNKS block in index.html; found ${chunkBlocks}.`);
    // Avoid overwriting simultaneous page edits while compiling.
    if (await readFile(htmlPath, 'utf8') !== originalHTML) {
      throw new Error('index.html changed during the build. Run again after the edit finishes.');
    }
    const coverHeader = nextHTML.match(/<header class="site-header"[\s\S]*?<\/header>/)?.[0];
    const coverHero = nextHTML.match(/<section class="hero"[\s\S]*?<\/section>/)?.[0];
    const coverFingerprint = coverHeader && coverHero
      ? createHash('sha256').update(coverHeader).update(coverHero).update(css).digest('hex') : null;
    const coverFresh = coverFingerprint && siteConfig.socialImage.sourceFingerprint === coverFingerprint;
    if (check) {
      if (!coverFresh) console.error('Sharing cover is stale. Render the current homepage and update its sourceFingerprint in data/site.json.');
      let fresh = nextHTML === originalHTML && coverFresh;
      if (await readFile(join(root, 'sitemap.xml'), 'utf8').catch(() => null) !== sitemap) {
        console.error('sitemap.xml is stale.');
        fresh = false;
      }
      for (const { name, bytes } of outputs) {
        const existing = await readFile(join(root, name)).catch(error => {
          if (error.code === 'ENOENT') return null;
          throw error;
        });
        if (!existing?.equals(bytes)) fresh = false;
      }
      if (!fresh) {
        console.error('Production bundles, page metadata, or sharing cover are stale. Complete the build and cover refresh after source edits finish.');
        console.error(`Expected: ${outputs.map(output => output.name).join(', ')}`);
        process.exitCode = 1;
        return;
      }
      console.log('Production bundles and metadata match the source and index.html.');
    } else {
      // Write bundles first so index.html never points at a not-yet-written file.
      for (const { name, bytes } of outputs) {
        await mkdir(dirname(join(root, name)), { recursive: true });
        await writeFile(join(root, name), bytes);
      }
      if (nextHTML !== originalHTML) {
        await writeFile(pendingHTML, nextHTML);
        await rename(pendingHTML, htmlPath);
      }
      await writeFile(join(root, 'sitemap.xml'), sitemap);
      console.log(`Built ${outputs.map(output => output.name).join(' and ')}.`);
      console.log('Synchronized entry URLs and page metadata; visible content, media and historical bundles are unchanged.');
    }
    console.log(`Bundled ${Object.keys(jsMeta.inputs).length} JS modules and ${styleSources.length} stylesheets with esbuild ${esbuildVersion}.`);
  } finally {
    await rm(temporary, { recursive: true, force: true });
    await rm(pendingHTML, { force: true });
  }
}

main().catch(error => {
  console.error(`Build failed: ${error.message}`);
  process.exitCode = 1;
});
