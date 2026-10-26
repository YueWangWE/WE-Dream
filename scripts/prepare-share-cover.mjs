#!/usr/bin/env node
// Reuse the current homepage, its stylesheet, and the real video-wall posters.
// Run after build-site.mjs, then capture the local export at 1600 x 840.
// This runs only during a release review, never in a visitor's browser.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const html = await readFile(join(root, 'index.html'), 'utf8');
const style = html.match(/<link rel="stylesheet" href="(styles\.bundle\.[a-f0-9]+\.css)">/)?.[1];
const header = html.match(/<header class="site-header"[\s\S]*?<\/header>/)?.[0];
const hero = html.match(/<section class="hero"[\s\S]*?<\/section>/)?.[0];
if (!style || !header || !hero) throw new Error('The homepage structure changed; review the export selectors.');
const css = await readFile(join(root, style));
const fingerprint = createHash('sha256').update(header).update(hero).update(css).digest('hex');
const output = join(root, '.local-preview');
await mkdir(output, { recursive: true });
await writeFile(join(output, 'share-cover.html'), `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex"><base href="../"><title>WE-Dream — share-cover preview</title><link rel="stylesheet" href="${style}">
<style>html,body{margin:0;width:1600px;height:840px;overflow:hidden}.hero{height:840px;min-height:840px;max-height:840px}.hero-content{padding-top:100px;padding-bottom:70px}.wall-drift{transform:scale(1)}*,*::before,*::after{animation:none!important;transition:none!important}.hero-tldr{text-shadow:0 1px 5px #fff}.hero-bottom{bottom:20px}</style>
</head><body>${header}<main>${hero}</main></body></html>`);
await writeFile(join(output, 'share-cover-source.json'), JSON.stringify({width:1600,height:840,fingerprint,stylesheet:style},null,2)+'\n');
console.log('Prepared .local-preview/share-cover.html at 1600 x 840.');
console.log('Capture with fonts loaded, review the image, then update data/site.json with the exported asset.');
