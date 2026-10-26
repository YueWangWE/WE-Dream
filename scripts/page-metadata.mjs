#!/usr/bin/env node
// Generate static page metadata from the visible homepage, without changing its body.
import { readFile, writeFile, rename, rm } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const startMarker = '<!-- PAGE_METADATA_START -->';
const endMarker = '<!-- PAGE_METADATA_END -->';
const attributesPattern = String.raw`(?:[^"'<>]|"[^"]*"|'[^']*')*`;
const namedEntities = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ',
  ndash: '–', mdash: '—', hellip: '…', lsquo: '‘', rsquo: '’',
  ldquo: '“', rdquo: '”', middot: '·', times: '×', copy: '©', reg: '®',
};

function decodeEntities(value) {
  return value.replace(/&(#x[\da-f]+|#\d+|[a-z][\da-z]+);/gi, (entity, name) => {
    if (name[0] !== '#') {
      if (!(name in namedEntities)) throw new Error(`Unsupported HTML entity ${entity} in visible page text.`);
      return namedEntities[name];
    }
    const point = /^#x/i.test(name) ? parseInt(name.slice(2), 16) : Number(name.slice(1));
    if (point < 1 || point > 0x10ffff || (point >= 0xd800 && point <= 0xdfff)) {
      throw new Error(`Invalid HTML entity ${entity}.`);
    }
    return String.fromCodePoint(point);
  });
}

function attributes(source) {
  const result = {};
  const pattern = /([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  for (const match of source.matchAll(pattern)) {
    result[match[1].toLowerCase()] = decodeEntities(match[2] ?? match[3] ?? match[4] ?? '');
  }
  return result;
}

function textContent(source) {
  return decodeEntities(source
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1\s*>/gi, '')
    .replace(/<br\b[^>]*>/gi, ' ')
    .replace(/<[^>]*>/g, '')).replace(/\s+/g, ' ').trim();
}

function classElement(html, tag, className) {
  const pattern = new RegExp(`<${tag}\\b(${attributesPattern})>([\\s\\S]*?)<\\/${tag}\\s*>`, 'gi');
  const found = [...html.matchAll(pattern)].filter(match =>
    (attributes(match[1]).class || '').split(/\s+/).includes(className));
  if (found.length !== 1) throw new Error(`Expected one ${tag}.${className}; found ${found.length}.`);
  return found[0][2];
}

function httpsURL(value, label) {
  let url;
  try { url = new URL(value); } catch { throw new Error(`${label} must be an absolute HTTPS URL.`); }
  if (url.protocol !== 'https:' || url.username || url.password) {
    throw new Error(`${label} must be an HTTPS URL without credentials.`);
  }
  return url;
}

function contributors(html) {
  const list = classElement(html, 'ul', 'author-list');
  const pattern = new RegExp(`<(a|span)\\b(${attributesPattern})>([\\s\\S]*?)<\\/\\1\\s*>`, 'gi');
  const people = [], coFirst = [], leads = [];
  for (const item of list.matchAll(/<li\b[^>]*>([\s\S]*?)<\/li\s*>/gi)) {
    const matches = [...item[1].matchAll(pattern)].filter(match =>
      (attributes(match[2]).class || '').split(/\s+/).includes('author-name'));
    if (matches.length !== 1) throw new Error('Each visible contributor must have exactly one name.');
    const match = matches[0], attrs = attributes(match[2]), name = textContent(match[3]);
    if (!name) throw new Error('An author-name element is empty.');
    const person = { '@type': 'Person', name };
    if (match[1].toLowerCase() === 'a' && attrs.href) {
      person.url = httpsURL(attrs.href, `${name}'s visible profile link`).href;
    }
    const roles = [];
    if (/class="author-mark mark-equal"/.test(item[1])) { coFirst.push(name); roles.push('Co-first author'); }
    if (/class="author-mark mark-lead"/.test(item[1])) { leads.push(name); roles.push('Project lead'); }
    if (/class="author-mark mark-corresponding"/.test(item[1])) roles.push('Corresponding author');
    if (roles.length) person.description = `${roles.join('; ')} of WE-Dream.`;
    people.push(person);
  }
  if (!people.length || new Set(people.map(person => person.name)).size !== people.length) {
    throw new Error('The visible author list must contain distinct, nonempty names.');
  }
  const creditText = [
    coFirst.length ? `Co-first authors: ${coFirst.join(', ')}.` : '',
    leads.length ? `Project lead: ${leads.join(', ')}.` : '',
  ].filter(Boolean).join(' ');
  return { people, creditText };
}

const escapeAttribute = value => String(value).replace(/[&<>"']/g, character => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[character]);

function metadataBlock(html, config) {
  const canonical = httpsURL(config.canonicalURL, 'canonicalURL');
  if (canonical.search || canonical.hash || !canonical.pathname.endsWith('/')) {
    throw new Error('canonicalURL must end in / and have no query or fragment.');
  }
  const image = config.socialImage;
  if (!image || typeof image.path !== 'string' || !image.path ||
      image.path.startsWith('/') || image.path.includes('\\') ||
      image.path.split('/').includes('..') || /[?#]/.test(image.path)) {
    throw new Error('socialImage.path must be a document-relative asset path.');
  }
  const imageURL = new URL(image.path, canonical);
  if (imageURL.origin !== canonical.origin || !imageURL.pathname.startsWith(canonical.pathname)) {
    throw new Error('The social image must stay under the canonical project path.');
  }
  if (!Number.isInteger(image.width) || image.width < 1 ||
      !Number.isInteger(image.height) || image.height < 1 ||
      typeof image.alt !== 'string' || !image.alt.trim()) {
    throw new Error('socialImage requires positive integer width/height and nonempty alt text.');
  }
  const imageType = { jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp', gif: 'image/gif' }[imageURL.pathname.split('.').pop().toLowerCase()];
  if (!imageType) throw new Error('The social image must use a supported image extension.');
  const paperTitle = textContent(classElement(html, 'p', 'hero-paper-title'));
  const subtitle = textContent(classElement(html, 'p', 'hero-subtitle'));
  const tldr = textContent(classElement(html, 'p', 'hero-tldr'));
  if (!/^TL\s*;\s*DR\b/i.test(tldr)) throw new Error('hero-tldr must start with the visible TL;DR label.');
  const description = tldr.replace(/^TL\s*;\s*DR\s*[:—–-]?\s*/i, '').trim();
  if (!paperTitle || !subtitle || !description) throw new Error('The visible title, subtitle and TL;DR must not be empty.');
  const title = `WE-Dream — ${paperTitle}`;
  const { people, creditText } = contributors(html);
  const searchDescription = [description, creditText].filter(Boolean).join(' ');
  const page = {
    '@context': 'https://schema.org', '@type': 'WebPage',
    '@id': `${canonical.href}#webpage`, url: canonical.href,
    name: `WE-Dream: ${paperTitle} ${subtitle}`, description,
    image: { '@type': 'ImageObject', url: imageURL.href, width: image.width, height: image.height, caption: image.alt },
    // These are contributors to the project page, not a scholarly citation's author order.
    contributor: people,
    ...(creditText ? { creditText } : {}),
  };
  const meta = (kind, key, value) => `  <meta ${kind}="${key}" content="${escapeAttribute(value)}">`;
  const json = JSON.stringify(page, null, 2)
    .replace(/</g, '\\u003c').replace(/>/g, '\\u003e').replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
  return [
    `  ${startMarker}`,
    `  <title>${escapeAttribute(title)}</title>`,
    meta('name', 'description', searchDescription),
    `  <link rel="canonical" href="${escapeAttribute(canonical.href)}">`,
    meta('property', 'og:type', 'website'),
    meta('property', 'og:site_name', 'WE-Dream'),
    meta('property', 'og:title', title),
    meta('property', 'og:description', description),
    meta('property', 'og:url', canonical.href),
    meta('property', 'og:image', imageURL.href),
    meta('property', 'og:image:type', imageType),
    meta('property', 'og:image:width', image.width),
    meta('property', 'og:image:height', image.height),
    meta('property', 'og:image:alt', image.alt),
    meta('name', 'twitter:card', 'summary_large_image'),
    meta('name', 'twitter:title', title),
    meta('name', 'twitter:description', description),
    meta('name', 'twitter:image', imageURL.href),
    meta('name', 'twitter:image:alt', image.alt),
    '  <script type="application/ld+json">',
    ...json.split('\n').map(line => `  ${line}`),
    '  </script>',
    `  ${endMarker}`,
  ].join('\n');
}

/** Return HTML with a single managed metadata block; the body is byte-preserved. */
export function renderPageMetadata(html, config) {
  const heads = [...html.matchAll(/<head\b[^>]*>([\s\S]*?)<\/head\s*>/gi)];
  if (heads.length !== 1) throw new Error(`Expected one head element; found ${heads.length}.`);
  const head = heads[0];
  let content = head[1];
  const starts = content.split(startMarker).length - 1;
  const ends = content.split(endMarker).length - 1;
  if (starts !== ends || starts > 1) throw new Error('Malformed or duplicate PAGE_METADATA markers.');
  if (starts) {
    const begin = content.indexOf(startMarker), end = content.indexOf(endMarker);
    if (end < begin) throw new Error('PAGE_METADATA markers are reversed.');
    content = content.slice(0, begin) + content.slice(end + endMarker.length);
  }
  // Match actual head tags, not arbitrary strings; leave scripts and comments intact.
  const tags = new RegExp(`<!--[\\s\\S]*?-->|<script\\b${attributesPattern}>[\\s\\S]*?<\\/script\\s*>|<title\\b${attributesPattern}>[\\s\\S]*?<\\/title\\s*>|<(?:meta|link)\\b${attributesPattern}>`, 'gi');
  content = content.replace(tags, tag => {
    if (/^<title\b/i.test(tag)) return '';
    const opening = tag.match(/^<(meta|link)\b([\s\S]*?)>$/i);
    if (!opening) return tag;
    const attrs = attributes(opening[2]);
    if (opening[1].toLowerCase() === 'link') {
      return (attrs.rel || '').toLowerCase().split(/\s+/).includes('canonical') ? '' : tag;
    }
    const key = (attrs.name || attrs.property || '').toLowerCase();
    return key === 'description' || key.startsWith('og:') || key.startsWith('twitter:') ? '' : tag;
  });
  const nextHead = content.replace(/^[ \t]+$/gm, '').replace(/\s*$/, '') + '\n' + metadataBlock(html, config) + '\n';
  const offset = head.index + head[0].indexOf('>') + 1;
  return html.slice(0, offset) + nextHead + html.slice(offset + head[1].length);
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 1 && args[0] === '--help') {
    console.log('Usage: node scripts/page-metadata.mjs [--check]\n\nSynchronize index.html metadata from its visible title, TL;DR and contributors.\n--check reports stale metadata without writing files.');
    return;
  }
  if (args.some(arg => arg !== '--check') || args.length > 1) throw new Error('Unknown option. Use --help for usage.');
  const htmlPath = join(root, 'index.html');
  const [original, configText] = await Promise.all([
    readFile(htmlPath, 'utf8'), readFile(join(root, 'data/site.json'), 'utf8'),
  ]);
  const next = renderPageMetadata(original, JSON.parse(configText));
  if (args.includes('--check')) {
    if (next !== original) {
      console.error('Page metadata is stale. Run node scripts/page-metadata.mjs.');
      process.exitCode = 1;
    } else console.log('Page metadata matches the visible homepage and data/site.json.');
    return;
  }
  if (next !== original) {
    const temporary = join(root, `.index.metadata-${process.pid}.tmp`);
    try {
      await writeFile(temporary, next);
      if (await readFile(htmlPath, 'utf8') !== original) throw new Error('index.html changed during metadata generation; run again after editing.');
      await rename(temporary, htmlPath);
    } finally { await rm(temporary, { force: true }); }
  }
  console.log('Page metadata is synchronized; visible content and embedded media are unchanged.');
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  main().catch(error => { console.error(`Metadata failed: ${error.message}`); process.exitCode = 1; });
}
