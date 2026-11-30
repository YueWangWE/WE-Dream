/* Routed attention inside the shared DiT. Two token lanes and their attention
 * masks show the routes sampled in mixed-routing training; the inference view
 * shows the same checkpoint in action-only and joint modes. The sequence of
 * draws is illustrative, not a schedule. */
const NS = 'http://www.w3.org/2000/svg';
const ORDER = ['C', 'V', 'A', 'S'];
const MEANING = {
  C: 'Clean visual context from preceding blocks',
  V: 'Noisy future-video tokens',
  A: 'Noisy action tokens',
  S: 'State token',
};
const INK = '#49677e';
const QUIET = '#6b7f93';
const TOKEN = {
  C: { fill: '#a9c6e2', stroke: '#86a9cc', ink: '#4d7397' },
  V: { fill: '#e1eef8', stroke: '#8fb4d2', ink: '#4f7da0' },
  A: { fill: '#f8e1e9', stroke: '#d6a0b6', ink: '#a9627f' },
  S: { fill: '#d5c9ea', stroke: '#a994cf', ink: '#75609e' },
};
const ROUTES = {
  joint: { label: 'Joint', color: '#9982bb', ink: '#6f578f', tint: '#f6f2fb', train: 'Joint · p', infer: 'Joint · 465 tokens' },
  action: { label: 'Action-only', color: '#5f96b8', ink: '#3f6f8e', tint: '#eff6fa', train: 'Action-only · 1 − p', infer: 'Action-only · 25 tokens' },
};
const ACCENT = { fill: '#f7d3a2', stroke: '#d99b4c', ink: '#9c6520', soft: '#fffaf2' };
// Query>key pairs that are enabled on both routes (block-causal attention).
const BASE = new Set(['C>C', 'V>C', 'V>V', 'V>A', 'V>S', 'A>C', 'A>A', 'A>S', 'S>S']);
const SAMPLES = ['joint', 'action', 'action', 'joint', 'action', 'joint', 'joint', 'action'];
const FACES = [[6], [0, 5], [0, 6, 5], [0, 1, 4, 5], [0, 1, 6, 4, 5], [0, 1, 2, 3, 4, 5]];
const FACE_ORDER = [4, 1, 3, 0, 5, 2, 4, 2];
const PERIOD = 3600;

export const ROUTING_SIZE = { desktop: { width: 792, height: 424 }, mobile: { width: 520, height: 1080 } };
const GEOMETRY = {
  desktop: {
    font: { tiny: 12, small: 13, body: 14, title: 24 },
    title: { x: 22, y: 38, anchor: 'start' }, subtitle: { x: 164, y: 37, anchor: 'start' },
    toggle: { x: 420, y: 9, width: 356, height: 38, split: 214 },
    sampler: { x: 12, y: 157, width: 124, height: 144 },
    lane: { x: 176, width: 604, height: 126, radius: 16, y: { joint: 98, action: 234 }, chip: { x: 12, y: 8, height: 25 } },
    token: { x: 40, y: 62, size: 24, gap: 5, slot: 19, tail: 17, lift: 26, drop: 30 },
    axis: { labels: 62, line: 70, symbols: 88 },
    mask: { cell: 21, gap: 3, joint: { x: 658, y: 122 }, action: { x: 658, y: 258 }, title: { x: 704.5, y: 62 } },
    legend: { y: 386 }, caption: { x: 396, y: 410, step: 0 },
  },
  mobile: {
    font: { tiny: 17, small: 18, body: 20, title: 30 },
    title: { x: 260, y: 46, anchor: 'middle' }, subtitle: { x: 260, y: 74, anchor: 'middle' },
    toggle: { x: 20, y: 92, width: 480, height: 50, split: 290 },
    sampler: { x: 20, y: 158, width: 480, height: 62 },
    lane: { x: 12, width: 496, height: 158, radius: 20, y: { joint: 292, action: 462 }, chip: { x: 12, y: 10, height: 34 } },
    token: { x: 22, y: 84, size: 32, gap: 5, slot: 20, tail: 14, lift: 32, drop: 36 },
    axis: { labels: 244, line: 254, symbols: 280 },
    mask: { cell: 38, gap: 4, joint: { x: 54, y: 716 }, action: { x: 306, y: 716 }, title: { x: 260, y: 640 }, headings: 652 },
    legend: { y: 918, step: 28, columns: [30, 270] }, caption: { x: 260, y: 1010, step: 26 },
  },
};
const CAPTIONS = {
  desktop: {
    train: ['Both routes train video + action · only the action queries’ access to future video changes'],
    infer: ['Same weights at inference · action-only omits future-video tokens: 25 instead of 465 per DiT pass'],
  },
  mobile: {
    train: ['Both routes train video + action.', 'Only the action queries’ access', 'to future video changes.'],
    infer: ['Same weights at inference.', 'Action-only omits future-video tokens:', '25 instead of 465 per DiT pass.'],
  },
};
let count = 0;
// The switch asks for attention only until a reader has used it once.

function el(tag, attributes, parent) {
  const node = document.createElementNS(NS, tag);
  Object.entries(attributes || {}).forEach(([key, value]) => node.setAttribute(key, value));
  parent?.append(node);
  return node;
}
function text(parent, value, x, y, size, { weight = 500, fill = INK, anchor = 'middle', ...rest } = {}) {
  const node = el('text', { x, y, 'text-anchor': anchor, ...rest }, parent);
  node.style.cssText = `font-family:inherit;font-size:${size}px;font-weight:${weight};fill:${fill};letter-spacing:-.01em;`;
  node.textContent = value;
  return node;
}
/** A token letter; noisy quantities carry a drawn tilde so no font fallback is needed. */
function symbol(parent, key, x, baseline, size, fill) {
  const group = el('g', {}, parent);
  text(group, key, x, baseline, size, { fill, weight: 600 });
  if (key === 'V' || key === 'A') {
    const width = size * .5, top = baseline - size * .86, height = size * .14;
    el('path', { d: `M${x - width / 2} ${top} q${width / 4} ${-height} ${width / 2} 0 t${width / 2} 0`, fill: 'none', stroke: fill, 'stroke-width': Math.max(1.1, size * .085), 'stroke-linecap': 'round' }, group);
  }
  el('title', {}, group).textContent = MEANING[key];
  return group;
}
const clamp = value => Math.max(0, Math.min(1, value));
const smooth = value => value * value * (3 - 2 * value);
const setOpacity = (node, value) => node.setAttribute('opacity', value.toFixed(3));

function tokenLayout(token) {
  const pitch = token.size + token.gap, items = [];
  let x = token.x;
  const group = (kind, total, dots) => {
    const start = x;
    for (let i = 0; i < total; i++) { items.push({ kind, x }); x += pitch; }
    const end = x - token.gap;
    let dot = null;
    if (dots) { dot = end + token.gap + token.slot / 2; x = end + token.gap * 2 + token.slot; }
    return { start, end, center: (start + end) / 2, dot };
  };
  const C = group('C', 2, true), V = group('V', 3, true), A = group('A', 2, true), S = group('S', 1, false);
  x = S.end + token.tail;
  const M = group('M', 2, false);
  return { items, C, V, A, S, M };
}

/** time is milliseconds; mode is 'train' or 'infer'; still freezes sampling. */
export function createRoutingVisual(parent, { prefix = 'wd-route', x = 0, y = 0, mobile = false, compact = false, spread = 0, onMode } = {}) {
  const id = `${prefix}-routing-${++count}`;
  const g = structuredClone(GEOMETRY[mobile ? 'mobile' : 'desktop']), f = g.font;
  if(compact && !mobile){
    // Shorter lanes for the one-window overview; everything inside keeps its order.
    g.lane.height=116; g.lane.y={joint:98,action:224}; g.lane.chip.y=6;
    g.lane.width-=8;
    g.sampler.x=20;
    g.toggle.x-=4;
    g.token.y=56;
    g.mask.cell=20; g.mask.joint.y=118; g.mask.action.y=244;
    g.sampler.y=147; g.legend.y=366; g.caption.y=390;
    g.mask.title.x=g.mask.joint.x+(g.mask.cell*4+g.mask.gap*3)/2;
    g.mask.title.y=g.mask.joint.y-34;
  }
  if (!mobile && spread) {
    g.toggle.x += spread;
    // Share new width between branches and token groups; keep the mask gap stable.
    g.lane.x += spread * .22;
    g.lane.width += spread * .78;
    g.token.gap += spread * .30 / 11;
    g.token.slot += spread * .48 / 3;
    g.mask.joint.x += spread;
    g.mask.action.x += spread;
    g.mask.title.x += spread;
    g.caption.x += spread / 2;
  }
  const captions = CAPTIONS[mobile ? 'mobile' : 'desktop'];
  const tokens = tokenLayout(g.token);
  const group = el('g', {
    class: 'wd-route', transform: `translate(${x} ${y})`, role: 'group',
    'data-routing-probability': '0.5', 'data-mode': 'train',
    'aria-label': 'Shared DiT with block-causal attention. Mixed-routing training samples one of two routes per microbatch with probability 0.5: on the joint route, action queries read the noisy future-video tokens; on the action-only route they do not. Both routes keep the video and action losses. At inference the same weights run in either mode; action-only omits future-video tokens and updates 25 instead of 465 tokens per DiT pass.',
  }, parent);
  el('style', {}, group).textContent = `
    .wd-route [data-show]{transition:opacity .38s ease}
    .wd-route[data-mode="train"] [data-show="infer"],.wd-route[data-mode="infer"] [data-show="train"]{opacity:0;pointer-events:none}
    .wd-route [data-route-mode]{cursor:pointer}
    .wd-route [data-route-mode]:focus{outline:none}
    .wd-route .wd-switch-surface{fill:#ffffff;fill-opacity:.7;stroke:#aebbd2;stroke-width:1.2;transition:fill .25s ease,fill-opacity .25s ease,stroke .25s ease}
    .wd-route [data-route-mode]:hover .wd-switch-surface{fill-opacity:1;stroke:#6f80aa}
    .wd-route [data-route-mode][aria-pressed="true"] .wd-switch-surface{fill:#62739f;fill-opacity:1;stroke:#62739f}
    .wd-route [data-route-mode]:focus-visible .wd-switch-surface{stroke:#3f6f8e;stroke-width:2.4}
    .wd-route [data-route-mode] text{transition:fill .25s ease}
    @media(prefers-reduced-motion:reduce){.wd-route [data-show],.wd-route .wd-switch-surface,.wd-route [data-route-mode] text{transition:none}}
  `;
  const defs = el('defs', {}, group);
  const hatch = el('pattern', { id: `${id}-hatch`, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, defs);
  el('rect', { width: 6, height: 6, fill: '#f3f5f8' }, hatch);
  el('path', { d: 'M0 0V6', stroke: '#b6c2ce', 'stroke-width': 1.6 }, hatch);
  const marker = (name, color) => {
    const node = el('marker', { id: `${id}-arrow-${name}`, markerWidth: 7, markerHeight: 7, refX: 5.6, refY: 3.5, orient: 'auto', markerUnits: 'userSpaceOnUse' }, defs);
    el('path', { d: 'M0 0 L7 3.5 L0 7', fill: 'none', stroke: color, 'stroke-width': 1.4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, node);
  };
  marker('joint', ROUTES.joint.color); marker('action', ROUTES.action.color); marker('accent', ACCENT.stroke);

  text(group, 'Shared DiT', g.title.x, g.title.y, f.title, { weight: 600, anchor: g.title.anchor, fill: '#425f76' });
  text(group, 'Block-causal attention', g.subtitle.x, g.subtitle.y, mobile ? f.body : f.small, { anchor: g.subtitle.anchor, fill: '#718497', weight: 400 });

  // View switch: sampled training routes or the two inference modes.
  const toggle = el('g', { class: 'wd-route-toggle', role: 'group', 'aria-label': 'Routed attention view' }, group);
  el('rect', { x: g.toggle.x, y: g.toggle.y, width: g.toggle.width, height: g.toggle.height, rx: g.toggle.height / 2, fill: '#e9eef6', stroke: '#d3dcea' }, toggle);
  const buttons = [['train', g.toggle.x, g.toggle.split, 'Mixed-routing training'], ['infer', g.toggle.x + g.toggle.split, g.toggle.width - g.toggle.split, 'Inference']].map(([mode, bx, width, label]) => {
    const inset = 4, height = g.toggle.height - inset * 2;
    const button = el('g', { role: 'button', tabindex: 0, 'data-route-mode': mode, 'aria-pressed': 'false', 'aria-label': mode === 'train' ? 'Show mixed-routing training' : 'Show inference with shared weights' }, toggle);
    el('title', {}, button).textContent = mode === 'train' ? 'Show the two routes sampled during training' : 'Show the same weights at inference';
    el('rect', { class: 'wd-switch-surface', x: bx + inset, y: g.toggle.y + inset, width: width - inset * 2, height, rx: height / 2 }, button);
    const caption = text(button, label, bx + width / 2, g.toggle.y + g.toggle.height / 2 + f.body * .35, f.body, { weight: 600 });
    const choose = () => { onMode?.(mode); };
    button.addEventListener('click', choose);
    button.addEventListener('keydown', event => { if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); choose(); } });
    return { mode, button, caption };
  });

  // Block axis and token counts per temporal block.
  const axis = el('g', { 'aria-hidden': 'true' }, group);
  const lx = g.lane.x, tick = mobile ? 6 : 5;
  const split = [(tokens.C.dot + g.token.slot / 2 + tokens.V.start) / 2, (tokens.S.end + tokens.M.start) / 2];
  el('path', { d: `M${lx + tokens.C.start} ${g.axis.line} H${lx + tokens.M.end} M${lx + split[0]} ${g.axis.line - tick} v${tick * 2} M${lx + split[1]} ${g.axis.line - tick} v${tick * 2}`, fill: 'none', stroke: '#c3cfdc', 'stroke-width': 1.1, 'stroke-linecap': 'round' }, axis);
  text(axis, 'Clean history', lx + tokens.C.center, g.axis.labels, f.tiny, { fill: QUIET });
  text(axis, 'Block i', lx + (tokens.V.start + tokens.S.end) / 2, g.axis.labels, f.tiny, { fill: INK, weight: 600 });
  text(axis, 'Block i+1', lx + tokens.M.center, g.axis.labels, f.tiny, { fill: '#93a2b1' });
  const counted = (key, total, center) => {
    const letter = f.small * .66, gap = f.small * .28, label = `×${total}`, width = letter + gap + label.length * f.small * .56;
    symbol(axis, key, lx + center - width / 2 + letter / 2, g.axis.symbols, f.small, TOKEN[key].ink);
    text(axis, label, lx + center - width / 2 + letter + gap, g.axis.symbols, f.small, { anchor: 'start', fill: QUIET, weight: 400 });
  };
  symbol(axis, 'C', lx + tokens.C.center, g.axis.symbols, f.small, TOKEN.C.ink);
  counted('V', 440, tokens.V.center); counted('A', 24, tokens.A.center); counted('S', 1, tokens.S.center);
  text(axis, 'masked', lx + tokens.M.center, g.axis.symbols, f.small, { fill: '#93a2b1', weight: 400 });
  text(axis, mobile ? 'Attention masks · rows query, columns key' : 'Attention mask', g.mask.title.x, g.mask.title.y, f.tiny, { fill: QUIET });

  const arcs = [], lanes = {}, masks = {}, branches = {}, refits = [];
  const measure = node => { try { return node.getComputedTextLength(); } catch { return 0; } };
  const square = (target, kind, sx, sy) => {
    const size = g.token.size, radius = size * .22;
    if (kind === 'M') return el('rect', { x: sx, y: sy, width: size, height: size, rx: radius, fill: '#f4f6f9', stroke: '#c3ccd7', 'stroke-width': 1, 'stroke-dasharray': '3 3' }, target);
    if (kind === 'omitted') return el('rect', { x: sx, y: sy, width: size, height: size, rx: radius, fill: `url(#${id}-hatch)`, stroke: '#b9c5d1', 'stroke-width': 1, 'stroke-dasharray': '3 3' }, target);
    const color = TOKEN[kind], node = el('g', {}, target);
    el('rect', { x: sx, y: sy, width: size, height: size, rx: radius, fill: color.fill, stroke: color.stroke, 'stroke-width': 1.1 }, node);
    if (kind === 'V' || kind === 'A') [[.3, .34], [.67, .3], [.47, .69]].forEach(([dx, dy]) => el('circle', { cx: sx + size * dx, cy: sy + size * dy, r: size * .05, fill: color.stroke }, node));
    return node;
  };
  const ellipsis = (target, cx, cy, fill) => [-1, 0, 1].forEach(i => el('circle', { cx: cx + i * (mobile ? 6 : 5), cy, r: mobile ? 2 : 1.6, fill }, target));
  function arc(target, d, { route, color, markerName, dashed = false, width = 1.5, opacity = .75, show = 'both', flow = true, period = 2100, offset = 0 }) {
    const path = el('path', { d, fill: 'none', stroke: color, 'stroke-width': width, 'stroke-opacity': opacity, 'stroke-linecap': 'round', 'marker-end': `url(#${id}-arrow-${markerName})`, ...(dashed ? { 'stroke-dasharray': '4 4' } : {}) }, target);
    const dot = flow ? el('circle', { r: mobile ? 3.4 : 2.7, fill: color, stroke: '#ffffff', 'stroke-width': 1.3, opacity: 0 }, target) : null;
    arcs.push({ path, dot, route, show, period, offset, length: null });
    return path;
  }
  // One pill per view, sized to its label; `center` overrides the left edge.
  function routeChip(target, route, left, top, height, center = null) {
    const style = ROUTES[route], pad = height * .52;
    ['train', 'infer'].forEach(mode => {
      const host = el('g', { 'data-show': mode }, target), value = style[mode];
      const surface = el('rect', { y: top, height, rx: height / 2, fill: '#ffffff', 'fill-opacity': .92, stroke: style.color, 'stroke-opacity': .7, 'stroke-width': 1 }, host);
      const caption = text(host, value, 0, top + height / 2 + f.small * .35, f.small, { weight: 600, fill: style.ink });
      const fit = () => {
        const width = (measure(caption) || value.length * f.small * .54) + pad * 2, x = center === null ? left : center - width / 2;
        surface.setAttribute('x', x); surface.setAttribute('width', width);
        caption.setAttribute('x', x + width / 2);
      };
      fit(); refits.push(fit);
    });
  }
  function buildLane(route) {
    const style = ROUTES[route], t = g.token, size = t.size;
    const lane = el('g', { 'data-route': route, transform: `translate(${g.lane.x} ${g.lane.y[route]})` }, group);
    const surface = el('rect', { x: 0, y: 0, width: g.lane.width, height: g.lane.height, rx: g.lane.radius, fill: style.tint, stroke: style.color, 'stroke-opacity': .45, 'stroke-width': 1 }, lane);
    routeChip(lane, route, g.lane.chip.x, g.lane.chip.y, g.lane.chip.height);
    const top = t.y - 3, bottom = t.y + size + 3, a = tokens.A.center, v = tokens.items.filter(item => item.kind === 'V')[1].x + size / 2;
    // Information flow into the action queries: context and state on every route.
    const c = tokens.C.center, s = tokens.S.center, left = a - size * .28, right = a + size * .28;
    arc(lane, `M${c} ${bottom} C${c + (left - c) * .22} ${bottom + t.drop} ${left - (left - c) * .22} ${bottom + t.drop} ${left} ${bottom + 1}`, { route, color: style.color, markerName: route, opacity: .6, period: 2400 });
    arc(lane, `M${s} ${bottom} C${s - (s - right) * .15} ${bottom + t.drop * .62} ${right + (s - right) * .15} ${bottom + t.drop * .62} ${right} ${bottom + 1}`, { route, color: style.color, markerName: route, opacity: .6, period: 1700, offset: .45 });
    const routed = `M${v} ${top} C${v + (a - v) * .2} ${top - t.lift} ${a - (a - v) * .2} ${top - t.lift} ${a} ${top - 1}`;
    if (route === 'joint') {
      arc(lane, routed, { route, color: ACCENT.stroke, markerName: 'accent', width: 2, opacity: .95, period: 1500, offset: .2 }).setAttribute('data-routed-arc', 'enabled');
    } else {
      const blocked = el('g', { 'data-show': 'train' }, lane);
      arc(blocked, routed, { route, color: ACCENT.stroke, markerName: 'accent', dashed: true, opacity: .8, show: 'train', flow: false }).setAttribute('data-routed-arc', 'blocked');
      const mx = (v + a) / 2, my = top - t.lift * .75, r = mobile ? 9 : 7, k = r * .4;
      el('circle', { cx: mx, cy: my, r, fill: '#ffffff', stroke: ACCENT.stroke, 'stroke-width': 1.4 }, blocked);
      el('path', { d: `M${mx - k} ${my - k} L${mx + k} ${my + k} M${mx + k} ${my - k} L${mx - k} ${my + k}`, stroke: ACCENT.ink, 'stroke-width': 1.5, 'stroke-linecap': 'round' }, blocked);
    }
    const row = el('g', {}, lane);
    const noisyVideo = route === 'action' ? el('g', { 'data-show': 'train' }, row) : row;
    tokens.items.forEach(item => square(item.kind === 'V' ? noisyVideo : row, item.kind, item.x, t.y));
    const mid = t.y + size / 2;
    ellipsis(row, tokens.C.dot, mid, TOKEN.C.stroke); ellipsis(noisyVideo, tokens.V.dot, mid, TOKEN.V.stroke); ellipsis(row, tokens.A.dot, mid, TOKEN.A.stroke);
    if (route === 'action') {
      const omitted = el('g', { 'data-show': 'infer', 'data-omitted-tokens': 'future-video' }, row);
      tokens.items.filter(item => item.kind === 'V').forEach(item => square(omitted, 'omitted', item.x, t.y));
      ellipsis(omitted, tokens.V.dot, mid, '#b9c5d1');
      text(omitted, 'omitted', tokens.V.center, top - (mobile ? 8 : 6), f.tiny, { fill: '#8b9aaa' });
    }
    lanes[route] = { lane, surface };
  }
  function buildMask(target, variant, mx, my) {
    const { cell, gap } = g.mask, step = cell + gap;
    const route = variant === 'joint' ? 'joint' : 'action';
    const node = el('g', { 'data-attention-matrix': 'C,V,A,S', 'data-mask': variant, role: 'img', 'aria-label': variant === 'joint' ? 'Joint route: action queries attend to noisy future-video keys.' : variant === 'action' ? 'Action-only route in training: action queries do not attend to noisy future-video keys; video queries are unchanged.' : 'Action-only inference: future-video queries and keys are omitted.' }, target);
    ORDER.forEach((key, i) => {
      symbol(node, key, mx + i * step + cell / 2, my - (mobile ? 9 : 6), f.tiny, TOKEN[key].ink);
      symbol(node, key, mx - (mobile ? 17 : 11), my + i * step + cell / 2 + f.tiny * .36, f.tiny, TOKEN[key].ink);
    });
    let halo = null, routed = null;
    ORDER.forEach((query, r) => ORDER.forEach((key, c) => {
      const cx = mx + c * step, cy = my + r * step;
      const omitted = variant === 'actionInfer' && (query === 'V' || key === 'V');
      const isRouted = query === 'A' && key === 'V' && !omitted;
      const enabled = !omitted && (BASE.has(`${query}>${key}`) || (isRouted && variant === 'joint'));
      if (isRouted) halo = el('rect', { x: cx - 4, y: cy - 4, width: cell + 8, height: cell + 8, rx: cell * .34, fill: ACCENT.fill, opacity: 0 }, node);
      const box = el('rect', {
        x: cx, y: cy, width: cell, height: cell, rx: cell * .24,
        fill: omitted ? `url(#${id}-hatch)` : isRouted ? (enabled ? ACCENT.fill : ACCENT.soft) : enabled ? '#d9e7f3' : '#ffffff',
        'fill-opacity': enabled || omitted || isRouted ? 1 : .6,
        stroke: omitted ? '#c5cfd9' : isRouted ? ACCENT.stroke : enabled ? '#b6cce0' : '#dfe6ee', 'stroke-width': isRouted ? 1.6 : 1,
        'data-query': query, 'data-key': key, 'data-visible': String(enabled), ...(omitted ? { 'data-omitted': 'true' } : {}), ...(isRouted ? { 'data-routed-cell': 'true' } : {}),
      }, node);
      if (isRouted) routed = box;
      if (enabled) el('path', { d: `M${cx + cell * .29} ${cy + cell * .52} l${cell * .15} ${cell * .16} l${cell * .28} ${-cell * .33}`, fill: 'none', stroke: isRouted ? ACCENT.ink : '#6e93b3', 'stroke-width': Math.max(1.5, cell * .075), 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, node);
    }));
    return { node, halo, routed, route };
  }
  function buildSampler() {
    const s = g.sampler, node = el('g', { 'data-node': 'route-sampler' }, group);
    el('rect', { x: s.x, y: s.y, width: s.width, height: s.height, rx: mobile ? 18 : 16, fill: '#ffffff', 'fill-opacity': .82, stroke: '#cfd5e6', 'stroke-width': 1 }, node);
    el('title', {}, node).textContent = 'Training draws the route once per microbatch with p = 0.5. The animation shows illustrative draws, not a schedule. At inference the route is selected, not sampled.';
    const train = el('g', { 'data-show': 'train' }, node), infer = el('g', { 'data-show': 'infer' }, node);
    const icon = mobile ? { x: s.x + 32, y: s.y + s.height / 2 } : { x: s.x + s.width / 2, y: s.y + 62 };
    const diceAt = `translate(${icon.x} ${icon.y})`;
    const dice = el('g', { transform: diceAt }, train);
    const half = mobile ? 16 : 13, pip = half * .5;
    el('rect', { x: -half, y: -half, width: half * 2, height: half * 2, rx: half * .42, fill: '#ffffff', stroke: '#aba2cd', 'stroke-width': 1.4 }, dice);
    const pips = [[-pip, -pip], [pip, -pip], [-pip, 0], [pip, 0], [-pip, pip], [pip, pip], [0, 0]].map(([cx, cy]) => el('circle', { cx, cy, r: half * .16, fill: '#8a80b6' }, dice));
    // Selector for inference: one checkpoint, lever on the deployed route.
    const lever = el('g', { transform: `translate(${icon.x} ${icon.y})` }, infer);
    el('path', { d: `M${-half} 0 L${half * .9} ${half * .85}`, stroke: ROUTES.action.color, 'stroke-width': 2.4, 'stroke-linecap': 'round' }, lever);
    el('circle', { cx: -half, cy: 0, r: half * .28, fill: '#ffffff', stroke: '#8f97b8', 'stroke-width': 1.5 }, lever);
    el('circle', { cx: half * .9, cy: -half * .85, r: half * .26, fill: '#ffffff', stroke: ROUTES.joint.color, 'stroke-width': 1.5 }, lever);
    el('circle', { cx: half * .9, cy: half * .85, r: half * .26, fill: ROUTES.action.color, stroke: ROUTES.action.color, 'stroke-width': 1.5 }, lever);
    const bar = mobile ? { x: s.x + s.width - 124, y: s.y + 20, width: 108 } : { x: s.x + 16, y: s.y + 84, width: s.width - 32 };
    el('rect', { x: bar.x, y: bar.y, width: bar.width / 2 - 1, height: 6, rx: 3, fill: ROUTES.joint.color }, train);
    el('rect', { x: bar.x + bar.width / 2 + 1, y: bar.y, width: bar.width / 2 - 1, height: 6, rx: 3, fill: ROUTES.action.color }, train);
    text(train, 'p', bar.x + bar.width / 4, bar.y + (mobile ? 28 : 22), f.small, { fill: ROUTES.joint.ink, weight: 500 });
    text(train, '1 − p', bar.x + bar.width * .75, bar.y + (mobile ? 28 : 22), f.small, { fill: ROUTES.action.ink, weight: 500 });
    if (mobile) {
      const tx = s.x + 62;
      text(train, 'Route sampled per microbatch', tx, s.y + 27, f.small, { anchor: 'start', weight: 600 });
      text(train, 'p = 0.5 · illustrative draws', tx, s.y + 50, f.tiny, { anchor: 'start', fill: QUIET, weight: 400 });
      text(infer, 'Shared weights', tx, s.y + 27, f.small, { anchor: 'start', weight: 600 });
      text(infer, 'One checkpoint · two inference modes', tx, s.y + 50, f.tiny, { anchor: 'start', fill: QUIET, weight: 400 });
    } else {
      const cx = s.x + s.width / 2;
      text(train, 'Mixed-routing', cx, s.y + 22, f.small, { weight: 500, fill: '#61788d' }); text(train, 'training', cx, s.y + 38, f.small, { weight: 500, fill: '#61788d' });
      text(train, 'p = 0.5', cx, s.y + 124, f.small, { fill: INK });
      text(train, 'per microbatch', cx, s.y + 139, f.tiny, { fill: '#718497', weight: 400 });
      text(infer, 'Shared', cx, s.y + 22, f.small, { weight: 500, fill: '#61788d' }); text(infer, 'weights', cx, s.y + 38, f.small, { weight: 500, fill: '#61788d' });
      text(infer, 'one checkpoint,', cx, s.y + 104, f.tiny, { fill: '#718497', weight: 400 });
      text(infer, 'two inference', cx, s.y + 120, f.tiny, { fill: '#718497', weight: 400 });
      text(infer, 'modes', cx, s.y + 136, f.tiny, { fill: '#718497', weight: 400 });
      // One draw fans out to the two routes.
      const fromX = s.x + s.width, fromY = s.y + s.height / 2;
      Object.keys(ROUTES).forEach(route => {
        const toY = g.lane.y[route] + g.lane.height / 2, toX = g.lane.x - 1, bend = (toX - fromX) * .55;
        const path = el('path', { d: `M${fromX} ${fromY} C${fromX + bend} ${fromY} ${toX - bend} ${toY} ${toX} ${toY}`, fill: 'none', stroke: ROUTES[route].color, 'stroke-width': 1.8, 'stroke-linecap': 'round', 'aria-hidden': 'true' }, group);
        const dot = el('circle', { r: 3.2, fill: ROUTES[route].color, stroke: '#ffffff', 'stroke-width': 1.4, opacity: 0, 'aria-hidden': 'true' }, group);
        branches[route] = { path, dot, length: null };
      });
      el('circle', { cx: fromX, cy: fromY, r: 3, fill: '#8f89b9', stroke: '#ffffff', 'stroke-width': 1.3, 'aria-hidden': 'true' }, group);
    }
    return { dice, diceAt, pips };
  }
  function buildLegend() {
    const legend = el('g', { 'data-node': 'routing-legend' }, group), size = f.small, box = size + 1;
    const entries = [['C', 'Clean context'], ['V', 'Noisy future video'], ['A', 'Noisy actions'], ['S', 'State'], ['R', 'Routed dependency']];
    const items = entries.map(([key, label]) => {
      const item = el('g', {}, legend);
      let cursor = box + size * .45;
      if (key === 'R') el('rect', { x: 0, y: -box + 2, width: box, height: box, rx: box * .24, fill: ACCENT.fill, stroke: ACCENT.stroke, 'stroke-width': 1.4 }, item);
      else {
        el('rect', { x: 0, y: -box + 2, width: box, height: box, rx: box * .24, fill: TOKEN[key].fill, stroke: TOKEN[key].stroke, 'stroke-width': 1.1 }, item);
        symbol(item, key, cursor + size * .33, 0, size, TOKEN[key].ink); cursor += size * .66 + size * .4;
      }
      const caption = text(item, label, cursor, 0, size, { anchor: 'start', fill: QUIET, weight: 400 });
      return { item, width: () => cursor + (measure(caption) || label.length * size * .5) };
    });
    if (mobile) { items.forEach(({ item }, i) => item.setAttribute('transform', `translate(${g.legend.columns[i % 2]} ${g.legend.y + Math.floor(i / 2) * g.legend.step})`)); return; }
    const fit = () => {
      const spacing = 24, widths = items.map(item => item.width()), total = widths.reduce((sum, width) => sum + width, 0) + spacing * (items.length - 1);
      let cursor = (ROUTING_SIZE.desktop.width + spread - total) / 2;
      items.forEach(({ item }, i) => { item.setAttribute('transform', `translate(${cursor} ${g.legend.y})`); cursor += widths[i] + spacing; });
    };
    fit(); refits.push(fit);
  }

  const sampler = buildSampler();
  buildLane('joint'); buildLane('action');
  const maskHost = el('g', { 'data-node': 'attention-masks' }, group);
  masks.joint = buildMask(maskHost, 'joint', g.mask.joint.x, g.mask.joint.y);
  masks.action = buildMask(el('g', { 'data-show': 'train' }, maskHost), 'action', g.mask.action.x, g.mask.action.y);
  masks.actionInfer = buildMask(el('g', { 'data-show': 'infer' }, maskHost), 'actionInfer', g.mask.action.x, g.mask.action.y);
  if (g.mask.headings) {
    const span = g.mask.cell * 4 + g.mask.gap * 3;
    Object.keys(ROUTES).forEach(route => routeChip(maskHost, route, 0, g.mask.headings, g.lane.chip.height, g.mask[route].x + span / 2));
  }
  buildLegend();
  ['train', 'infer'].forEach(mode => {
    const host = el('g', { 'data-show': mode, 'data-node': `routing-caption-${mode}` }, group);
    captions[mode].forEach((line, i) => text(host, line, g.caption.x, g.caption.y + i * g.caption.step, mobile ? f.body : f.small, { fill: '#718497', weight: 400 }));
  });

  let destroyed = false, shownMode = null, shownFace = -1;
  function render({ time = 0, still = false, active = true, mode = 'train' } = {}) {
    if (destroyed) return;
    if (mode !== 'infer') mode = 'train';
    if (mode !== shownMode) {
      shownMode = mode;
      group.setAttribute('data-mode', mode);
      buttons.forEach(({ mode: own, button, caption }) => {
        const pressed = own === mode;
        button.setAttribute('aria-pressed', String(pressed));
        caption.style.fill = pressed ? '#ffffff' : '#4d6480';
      });
    }
    const moving = active && !still;
    group.setAttribute('data-motion-state', moving ? 'running' : 'still');
    // weight: how strongly each route is the current draw (training) or the deployed mode.
    let weight = { joint: 1, action: 1 }, pulse = null, index = 0, local = 1;
    if (mode === 'infer') weight = { joint: .5, action: 1 };
    else if (moving) {
      index = Math.floor(time / PERIOD) % SAMPLES.length; local = (time % PERIOD) / PERIOD;
      const current = SAMPLES[index], previous = SAMPLES[(index + SAMPLES.length - 1) % SAMPLES.length];
      const blend = smooth(clamp((local - .1) / .14));
      const joint = (previous === 'joint' ? 1 - blend : 0) + (current === 'joint' ? blend : 0);
      weight = { joint, action: 1 - joint };
      pulse = { route: current, progress: clamp((local - .05) / .2) };
    }
    group.setAttribute('data-sampled-route', mode === 'train' && moving ? SAMPLES[index] : mode === 'infer' ? 'action' : 'both');
    Object.keys(ROUTES).forEach(route => {
      const w = weight[route], lane = lanes[route], branch = branches[route];
      setOpacity(lane.lane, .62 + .38 * w);
      lane.surface.setAttribute('stroke-opacity', (.3 + .6 * w).toFixed(3));
      lane.surface.setAttribute('stroke-width', (1 + (moving || mode === 'infer' ? .8 * w : 0)).toFixed(2));
      if (!branch) return;
      branch.path.setAttribute('stroke-opacity', (.28 + .72 * w).toFixed(3));
      const travelling = pulse && pulse.route === route && pulse.progress > 0 && pulse.progress < 1;
      setOpacity(branch.dot, travelling ? Math.sin(pulse.progress * Math.PI) : 0);
      if (!travelling) return;
      branch.length ??= branch.path.getTotalLength();
      const point = branch.path.getPointAtLength(branch.length * smooth(pulse.progress));
      branch.dot.setAttribute('cx', point.x); branch.dot.setAttribute('cy', point.y);
    });
    const face = moving && mode === 'train' ? FACE_ORDER[index % FACE_ORDER.length] : 4;
    if (face !== shownFace) { shownFace = face; sampler.pips.forEach((pip, i) => setOpacity(pip, FACES[face].includes(i) ? 1 : 0)); }
    const roll = moving && mode === 'train' && local < .12 ? Math.sin(local / .12 * Math.PI * 2) * 16 * (1 - local / .12) : 0;
    sampler.dice.setAttribute('transform', `${sampler.diceAt} rotate(${roll.toFixed(2)})`);
    arcs.forEach(flow => {
      if (!flow.dot) return;
      const w = weight[flow.route], visible = moving && (flow.show === 'both' || flow.show === mode) && w > .45;
      if (!visible) { setOpacity(flow.dot, 0); return; }
      flow.length ??= flow.path.getTotalLength();
      const progress = ((time / flow.period + flow.offset) % 1 + 1) % 1;
      const point = flow.path.getPointAtLength(flow.length * progress);
      flow.dot.setAttribute('cx', point.x); flow.dot.setAttribute('cy', point.y);
      setOpacity(flow.dot, Math.sin(progress * Math.PI) * .95 * clamp((w - .45) / .3));
    });
    const breath = moving ? .5 + .5 * Math.sin(time / 380) : .5;
    setOpacity(masks.joint.halo, moving ? weight.joint * (.25 + .5 * breath) : .3);
    masks.action.routed.setAttribute('stroke-width', (1.6 + (moving ? weight.action * breath * 1.1 : 0)).toFixed(2));
    setOpacity(masks.joint.node, .62 + .38 * weight.joint);
    setOpacity(masks.action.node, .62 + .38 * weight.action);
  }
  render({ still: true });
  // Labels are measured for their pills; measure again once the web font is in.
  document.fonts?.ready.then(() => { if (!destroyed) refits.forEach(fit => fit()); }).catch(() => {});
  const laneMid = route => y + g.lane.y[route] + g.lane.height / 2;
  return {
    render,
    anchors: { actionLaneY: laneMid('action'), jointLaneY: laneMid('joint') },
    destroy() { destroyed = true; group.remove(); },
  };
}
