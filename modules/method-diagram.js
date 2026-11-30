/* Original WE-Dream overview: a fixed architecture, not a sequence of slides. */
import { ROUTING_SIZE, createRoutingVisual } from './method-routing.js?v=v38';
import { createFrozenMark } from './frozen-mark.js?v=v38';
export const METHOD_OVERVIEW = {
  "title": "A world-action model for whole-body control.",
  "caption": "World-action models (WAMs) connect video-generative priors to robot control by jointly predicting future observations and actions. WE-Dream is a 16B-parameter humanoid WAM with two key ingredients: latent-action pretraining on up to 10,000 hours of human egocentric video, and routed attention that retains video supervision during training while enabling action-only inference. Multi-task robot post-training adapts the shared model to G1, and real-time chunking supports continuous whole-body execution."
};
export const METHOD_PARTS = [
  {
    "key": "pretrain",
    "label": "Latent-action pretraining",
    "title": "Scaling humanoid WAMs with latent actions.",
    "caption": "Scaling humanoid WAMs with human video requires an action representation that transfers across embodiments. We use a frozen latent action model to encode consecutive frames into visual-transition codes, and train WE-Dream to jointly predict these codes and future video. Latent actions capture interaction semantics without prescribing human hand kinematics. In our controlled comparison, this objective transfers better than hand-pose supervision or action-free video pretraining; scaling the human-video data further improves downstream performance."
  },
  {
    "key": "posttrain",
    "label": "Robot post-training",
    "title": "Multi-task post-training for whole-body control.",
    "caption": "We adapt the pretrained WAM to Unitree G1 using demonstrations from nine household task families. The policy retains the shared video-action backbone and learns robot-specific state and action interfaces, with all trainable parameters optimized jointly. Conditioned on egocentric observations, language and joint positions, it predicts whole-body commands that combine hand and neck targets with SONIC latent body commands. This produces one policy for manipulation coordinated with walking, turning and changes in posture."
  },
  {
    "key": "routing",
    "label": "Routed attention",
    "title": "Routed attention for action-only inference.",
    "panelTitle": "World-action model · Routed attention",
    "caption": "WE-Dream processes video, action and state tokens in one shared DiT. A frozen VAE embeds video, trainable encoders embed actions and state, and text and reference-image features enter through cross-attention. Block-causal attention denoises each block’s future video and actions from preceding clean observations. Routed attention then samples, with p = 0.5, whether action queries can read the noisy future-video tokens. Both routes keep the video and action flow-matching losses, so one checkpoint supports joint inference and action-only inference, which predicts actions without generating future video."
  },
  {
    "key": "deploy",
    "label": "Action-only deployment",
    "title": "Real-time deployment of the 16B-parameter policy.",
    "caption": "Action-only inference omits future-video denoising while retaining observed visual context, the instruction and robot state, updating 25 instead of 465 tokens per DiT pass. We combine it with inference acceleration, FP8 quantization and real-time chunking to deploy the 16B-parameter policy on a single RTX 5090. The model predicts 24-action chunks and replans every 12 actions, running prediction alongside execution and using soft guidance for smooth handovers. The resulting continuous 30 Hz command stream drives the hands and neck directly and the body through SONIC."
  }
];

export function sampleMethodFlow(time, index) {
  return ((time / (2700 + index % 4 * 280) + index * .17) % 1 + 1) % 1;
}

const NS = 'http://www.w3.org/2000/svg';
const COLORS = ['#a291c5', '#7eaac3', '#929dc4', '#76ac9e'];
const PANEL_ACCENTS = ['#927cae', '#6c94af', '#7b8eaf', '#659781'];
const ACTION_COLORS = ['#c4ddeb', '#d5c9e7', '#c2ddd0'];
let instances = 0;

// Schematic world time, not measured latency: H=24 and S=12 match the G1 RTC
// client. A ready chunk takes over at the current world step (t_new=t_old-S).
export function sampleRTCExecution(time = 0, delaySteps = 5) {
  const horizon = 24, stride = 12;
  const world = 36 + Math.max(0, time) / 150;
  const launched = Math.floor(world / stride);
  const active = world >= launched * stride + delaySteps ? launched : launched - 1;
  return { world, launched, active, activeStep: world - active * stride, horizon, stride, delaySteps };
}
function element(tag, attributes, parent) {
  const node = document.createElementNS(NS, tag);
  Object.entries(attributes || {}).forEach(([key, value]) => node.setAttribute(key, value));
  parent?.append(node);
  return node;
}
function label(parent, value, x, y, attributes = {}) {
  const node = element('text', { x, y, ...attributes }, parent);
  node.textContent = value;
  return node;
}
function rect(parent, x, y, width, height, attributes = {}) {
  return element('rect', { x, y, width, height, rx: 14, class: 'wd-node', 'fill-opacity': .94, fill: '#fcfdff', stroke: '#d1deea', 'stroke-width': 1.2, ...attributes }, parent);
}
function geometry(mobile, compact = false) {
  return mobile ? {
    viewBox: [0, 0, 600, 4016],
    parts: [
      { x: 20, y: 20, w: 560, h: 470 },
      { x: 20, y: 550, w: 560, h: 530 },
      { x: 20, y: 1140, w: 560, h: 1706 },
      { x: 20, y: 2906, w: 560, h: 1086 },
    ],
    videos: {
      human: { x: 60, y: 115, width: 480, height: 270 },
      robot: { x: 60, y: 645, width: 480, height: 270 },
      execution: { x: 50, y: 3691, width: 500, height: 281.25 },
    },
  } : {
    // Data on top, the model as the largest panel, deployment beside it.
    viewBox: [0, 0, 1320, 1160],
    parts: [
      { x: 20, y: 25, w: 565, h: 300 },
      { x: 735, y: 25, w: 565, h: 300 },
      { x: 20, y: 385, w: 840, h: compact ? 630 : 750 },
      { x: 910, y: 385, w: 390, h: compact ? 630 : 750 },
    ],
    videos: {
      human: { x: 44, y: 111, width: 320, height: 180 },
      robot: { x: 759, y: 111, width: 320, height: 180 },
      execution: compact ? { x: 973, y: 851, width: 264, height: 148.5 } : { x: 934, y: 933, width: 342, height: 192.375 },
    },
  };
}

export function createMethodDiagram(host, { onFocus, onRouteMode, desktopOnly = false, compact = false, getHorizontalScale = () => 1 } = {}) {
  const prefix = `wd-method-${++instances}`;
  const svg = element('svg', { class: 'wd-diagram', role: 'group', 'aria-label': 'Complete WE-Dream method: human-video pretraining and robot post-training feed a shared world-action model with routed attention, which is deployed with action-only inference.', preserveAspectRatio: 'xMidYMid meet' }, host);
  svg.style.cssText = 'display:block;width:100%;height:auto;overflow:visible;';
  const defs = element('defs', {}, svg);
  COLORS.forEach((color, index) => {
    const gradient = element('linearGradient', { id: `${prefix}-panel-${index}`, x1: '0%', y1: '0%', x2: '100%', y2: '100%' }, defs);
    element('stop', { offset: '0%', 'stop-color': '#ffffff', 'stop-opacity': '.96' }, gradient);
    element('stop', { offset: '100%', 'stop-color': ['#f0ebf8', '#eaf4fa', '#edf0f9', '#eaf5ef'][index], 'stop-opacity': '.86' }, gradient);
    const activeGradient = element('linearGradient', { id: `${prefix}-panel-${index}-active`, x1: '0%', y1: '0%', x2: '100%', y2: '100%' }, defs);
    element('stop', { offset: '0%', 'stop-color': '#ffffff', 'stop-opacity': '.98' }, activeGradient);
    element('stop', { offset: '100%', 'stop-color': ['#e9dff3', '#dfeef7', '#e2e7f5', '#dfeee5'][index], 'stop-opacity': '.96' }, activeGradient);
    const arrow = element('marker', { id: `${prefix}-arrow-${index}`, markerWidth: 7, markerHeight: 7, refX: 6, refY: 3.5, orient: 'auto', markerUnits: 'userSpaceOnUse' }, defs);
    element('path', { d: 'M0 0 L7 3.5 L0 7', fill: 'none', stroke: color, 'stroke-width': 1.4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, arrow);
  });
  ACTION_COLORS.forEach((color, index) => {
    const gradient = element('linearGradient', { id: `${prefix}-action-glass-${index}`, x1: '0%', y1: '0%', x2: '100%', y2: '100%' }, defs);
    element('stop', { offset: '0%', 'stop-color': '#ffffff', 'stop-opacity': '.95' }, gradient);
    element('stop', { offset: '42%', 'stop-color': color, 'stop-opacity': '.28' }, gradient);
    element('stop', { offset: '100%', 'stop-color': color, 'stop-opacity': '.72' }, gradient);
  });
  const style = element('style', {}, svg);
  style.textContent = `
    .wd-diagram text{font-family:inherit;fill:#425f76;font-size:18px;font-weight:500;letter-spacing:-.02em}
    .wd-diagram .wd-part{cursor:pointer;transition:opacity .28s ease}
    .wd-diagram .wd-part:focus{outline:none}
    .wd-diagram .wd-part:focus-visible .wd-panel{stroke:#81a9bf;stroke-width:2.4}
    .wd-diagram .wd-panel{stroke:#dce4ed;stroke-width:1;transition:stroke .28s ease,stroke-width .28s ease}
    .wd-diagram .wd-part-number{font-size:13px;letter-spacing:.13em;fill:#70869a}
    .wd-diagram .wd-part-title{font-size:20px;font-weight:600}
    .wd-diagram .wd-small{font-size:14px;fill:#627b90;font-weight:400;letter-spacing:0}
    .wd-diagram .wd-quiet{font-size:13px;fill:#6d8195;font-weight:400;letter-spacing:0}
    .wd-diagram .wd-core-title{font-size:24px;font-weight:600}
    .wd-diagram .wd-vector-title{font-size:17px;font-weight:500}
    .wd-diagram .wd-component{font-size:16px}
    .wd-diagram .wd-enc-label{font-size:15px;font-weight:500;fill:#56708a;letter-spacing:0}
    .wd-diagram .wd-enc-box{font-size:15px}
    .wd-diagram [data-node="video-head"] text,.wd-diagram [data-node="action-decoder"] text,.wd-diagram [data-node="loss"] text:first-of-type{font-size:16px}
    .wd-diagram .wd-chip{font-size:14px;font-weight:600;fill:#57688f;letter-spacing:0}
    .wd-diagram .wd-bar-label{font-size:13px;fill:#627b90;font-weight:500;letter-spacing:0}
    .wd-diagram .wd-bar-note{font-size:11px;fill:#627b90;font-weight:500;letter-spacing:0}
    .wd-diagram .wd-bar-value{font-size:14px;font-weight:600;fill:#4d6a80;letter-spacing:0;font-variant-numeric:tabular-nums}
    .wd-diagram .wd-speedup{font-size:17px;font-weight:600;fill:#497964}
    .wd-diagram .wd-wire{fill:none;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}
    .wd-diagram .wd-flow-dot{stroke:white;stroke-width:1.5}
    .wd-diagram[data-mobile="true"] text{font-size:24px}
    .wd-diagram[data-mobile="true"] .wd-part-title{font-size:26px}
    .wd-diagram[data-mobile="true"] .wd-part-number{font-size:16px}
    .wd-diagram[data-mobile="true"] .wd-small{font-size:20px}
    .wd-diagram[data-mobile="true"] .wd-quiet{font-size:18px}
    .wd-diagram[data-mobile="true"] .wd-core-title{font-size:30px}
    .wd-diagram[data-mobile="true"] .wd-vector-title{font-size:23px}
    .wd-diagram[data-mobile="true"] .wd-component{font-size:22px}
    .wd-diagram[data-mobile="true"] .wd-enc-label{font-size:20px}
    .wd-diagram[data-mobile="true"] .wd-enc-box{font-size:21px}
    .wd-diagram[data-mobile="true"] [data-node="video-head"] text,.wd-diagram[data-mobile="true"] [data-node="action-decoder"] text,.wd-diagram[data-mobile="true"] [data-node="loss"] text:first-of-type{font-size:23px}
    .wd-diagram[data-mobile="true"] .wd-chip{font-size:19px}
    .wd-diagram[data-mobile="true"] .wd-bar-label{font-size:18px}
    .wd-diagram[data-mobile="true"] .wd-bar-note{font-size:15px}
    .wd-diagram[data-mobile="true"] .wd-bar-value{font-size:19px}
    .wd-diagram[data-mobile="true"] .wd-speedup{font-size:24px}
    @media(prefers-reduced-motion:reduce){.wd-diagram .wd-part,.wd-diagram .wd-panel{transition:none}}
  `;
  let mobile = !desktopOnly && window.matchMedia('(max-width: 760px)').matches;
  let horizontalScale = getHorizontalScale();
  function currentGeometry() {
    const next = geometry(mobile, compact);
    if (compact && !mobile) {
      next.parts[2].w *= horizontalScale;
      next.parts[3].w *= horizontalScale;
      next.videos.execution.x += (next.parts[3].w - 390) / 2;
    }
    return next;
  }
  let layout = currentGeometry();
  let root, parts = [], flows = [], rtc = null, tokenBars = null, routingVisual = null, frozenMark = null, staticMarks = [];
  let routeMode = 'train';
  let last = { focus: null, time: 0, still: false };
  let previousFocus = Symbol();
  let destroyed = false;

  function panel(index) {
    const p = layout.parts[index];
    const group = element('g', { class: 'wd-part', 'data-part': METHOD_PARTS[index].key, role: 'button', tabindex: 0, 'aria-label': `Focus ${METHOD_PARTS[index].label}` }, root);
    const background = rect(group, p.x, p.y, p.w, p.h, { class: 'wd-panel', rx: 23, fill: `url(#${prefix}-panel-${index})` });
    if(!compact)label(group, `0${index + 1}${index === 2 ? ' / MODEL' : index === 3 ? ' / DEPLOYMENT' : ''}`, p.x + 24, p.y + (mobile ? 32 : 27), { class: 'wd-part-number' });
    label(group, index === 2 ? (mobile || compact ? 'World-action model' : METHOD_PARTS[index].panelTitle) : METHOD_PARTS[index].label, p.x + 24, p.y + (mobile ? (compact ? 50 : 66) : compact ? 36 : 55), { class: 'wd-part-title' });
    group.addEventListener('click', () => onFocus?.(index));
    group.addEventListener('keydown', event => { if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); onFocus?.(index); } });
    parts.push({ group, background });
    return group;
  }
  function wire(parent, d, part, { id, owners = [part], opacity = .7, animate = true } = {}) {
    const group = element('g', { 'aria-hidden': 'true', ...(id ? { 'data-link': id } : {}) }, parent);
    const path = element('path', { d, class: 'wd-wire', stroke: COLORS[part], 'stroke-opacity': opacity, 'marker-end': `url(#${prefix}-arrow-${part})` }, group);
    const dot = element('circle', { r: mobile ? 3.1 : 2.7, class: 'wd-flow-dot', fill: COLORS[part] }, group);
    flows.push({ group, path, dot, owners, animate, length: null });
    return path;
  }
  function box(parent, id, x, y, width, height, title, sub = '', attributes = {}) {
    const group = element('g', { 'data-node': id }, parent);
    rect(group, x, y, width, height, attributes);
    label(group, title, x + width / 2, y + height / 2 + (sub ? -2 : 6), { 'text-anchor': 'middle' });
    if (sub) label(group, sub, x + width / 2, y + height / 2 + (mobile ? 25 : 19), { class: 'wd-small', 'text-anchor': 'middle' });
    return group;
  }
  function videoSlot(parent, name) {
    const slot = layout.videos[name];
    rect(parent, slot.x, slot.y, slot.width, slot.height, { 'data-node': `${name}-video`, fill: '#e8edf0', stroke: '#dce5eb', rx: 15 });
  }
  function actionVector(parent, id, x, y, width, height) {
    const group = element('g', { 'data-node': id, 'data-dimension': '80' }, parent);
    // One shared enclosure preserves vector identity; its components are light,
    // connected capsules rather than three unrelated output boxes.
    rect(group, x + 1, y + 3, width - 2, height, { rx: 20, fill: '#b9c9d7', 'fill-opacity': .08, stroke: 'none' });
    rect(group, x, y, width, height, { rx: 20, fill: '#ffffff', 'fill-opacity': .34, stroke: '#ccdbe5', 'stroke-opacity': .74, 'stroke-width': 1 });
    const pad = mobile ? 6 : 4;
    const gap = mobile ? 6 : 4;
    const innerWidth = width - pad * 2 - gap * 2;
    const fractions = [.20, .25, .55];
    const names = ['Neck', 'Hands', 'SONIC token'];
    const dimensions = [2, 14, 64];
    let offset = x + pad;
    const centers = [];
    fractions.forEach((fraction, i) => {
      const w = innerWidth * fraction;
      const center = offset + w / 2;
      centers.push(center);
      rect(group, offset, y + pad, w, height - pad * 2, {
        rx: mobile ? 18 : 15,
        fill: `url(#${prefix}-action-glass-${i})`, 'fill-opacity': 1,
        stroke: ACTION_COLORS[i], 'stroke-opacity': .8, 'stroke-width': 1,
        'data-action-component': ['neck', 'hands', 'body'][i], 'data-dimension': dimensions[i],
      });
      label(group, names[i], center, y + height / 2 - 3, { class: 'wd-component', 'text-anchor': 'middle' });
      label(group, `${dimensions[i]}D`, center, y + height / 2 + (mobile ? 24 : 18), { class: 'wd-small', 'text-anchor': 'middle' });
      offset += w + gap;
    });
    return { direct: (centers[0] + centers[1]) / 2, sonic: centers[2] };
  }

  function drawPretrain() {
    const g = panel(0), p = layout.parts[0], video = layout.videos.human;
    videoSlot(g, 'human');
    // Desktop places the targets beside the footage; mobile stacks them below it.
    const side = video.x + video.width + 24;
    const lam = mobile ? { x: 60, y: 416, w: 205, h: 54 } : { x: side, y: video.y + 14, w: p.x + p.w - 24 - side, h: 46 };
    const target = mobile ? { x: 330, y: 409, w: 210, h: 68 } : { x: side, y: video.y + 94, w: lam.w, h: 56 };
    const frozen = box(g, 'lam', lam.x, lam.y, lam.w, lam.h, 'Frozen LAM', '', { 'stroke-dasharray': '4 4' });
    frozen.querySelector('text').style.fontSize = mobile ? '22px' : '16px';
    frozenMark = createFrozenMark(frozen, {
      x: lam.x - (mobile ? 14 : 10), y: lam.y - (mobile ? 20 : 14),
      size: mobile ? 44 : 32, variant: 'glassSnowflake',
    });
    const latent = box(g, 'latent-targets', target.x, target.y, target.w, target.h, 'Latent action', '32D', { fill: '#f5eff9', stroke: '#d4c5e1' });
    element('title', {}, latent).textContent = 'A frozen latent action model encodes consecutive frames into 32D latent actions. Human pretraining uses a 1D dummy state.';
    if (mobile) {
      const center = 300, end = video.y + video.height, lamCenter = lam.x + lam.w / 2, turnY = lam.y - 11;
      wire(g, `M${center} ${end + 1} V${turnY - 5} Q${center} ${turnY} ${center - 5} ${turnY} H${lamCenter + 5} Q${lamCenter} ${turnY} ${lamCenter} ${turnY + 5} V${lam.y - 3}`, 0, { id: 'human-to-lam' });
      wire(g, `M${lam.x + lam.w + 1} ${lam.y + lam.h / 2} H${target.x - 3}`, 0, { id: 'lam-to-latent' });
    } else {
      const center = lam.x + lam.w / 2;
      wire(g, `M${video.x + video.width + 2} ${lam.y + lam.h / 2} H${lam.x - 3}`, 0, { id: 'human-to-lam' });
      wire(g, `M${center} ${lam.y + lam.h + 1} V${target.y - 3}`, 0, { id: 'lam-to-latent' });
      label(g, 'Dummy state · 1D', center, target.y + target.h + 22, { class: 'wd-quiet', 'text-anchor': 'middle' });
    }
  }
  function drawPosttrain() {
    const g = panel(1), p = layout.parts[1], video = layout.videos.robot;
    videoSlot(g, 'robot');
    if (mobile) {
      label(g, 'Robot action', 60, 950, { class: 'wd-vector-title' });
      actionVector(g, 'robot-targets', 60, 970, 480, 70);
      return;
    }
    const x = video.x + video.width + 24, width = p.x + p.w - 24 - x, center = x + width / 2;
    const action = box(g, 'robot-targets', x, video.y + 6, width, 56, 'Robot action', '80D', { fill: '#eef5fa', stroke: '#c5d9e6' });
    action.setAttribute('data-dimension', '80');
    element('title', {}, action).textContent = 'An 80D whole-body command: 14D hand targets, 2D neck targets and a 64D SONIC latent body command.';
    label(g, 'Hands · Neck · SONIC token', center, video.y + 82, { class: 'wd-quiet', 'text-anchor': 'middle' });
    const state = box(g, 'robot-state', x, video.y + 102, width, 56, 'Robot state', '45D', { fill: '#f1eff9', stroke: '#d0cbe6' });
    element('title', {}, state).textContent = '45D proprioceptive state.';
  }
  // Fig. 2(c): modality encoders, the shared DiT with routed attention, and the two heads.
  function drawModel() {
    const g = panel(2), p = layout.parts[2];
    const chip = mobile ? { x: p.x + p.w - 214, y: p.y + 16, w: 190, h: 38 } : { x: p.x + p.w - 174, y: p.y + 19, w: 150, h: 30 };
    if(!compact)rect(g, chip.x, chip.y, chip.w, chip.h, { rx: chip.h / 2, fill: '#ffffff', 'fill-opacity': .8, stroke: '#c9d0e6' });
    if(!compact)label(g, '16B parameters', chip.x + chip.w / 2, chip.y + chip.h / 2 + (mobile ? 7 : 5), { class: 'wd-chip', 'text-anchor': 'middle' });
    const size = {...ROUTING_SIZE[mobile ? 'mobile' : 'desktop']};
    if (compact && !mobile) { size.height = 404; size.width = p.w - 40; }

    const dit = mobile ? { x: 40, y: p.y + 388, ...size } : { x: p.x + (compact ? 20 : 24), y: p.y + (compact ? 152 : 212), ...size };
    const encoders = [
      { id: 'video', label: 'Video', title: 'VAE + patch embed', tokens: ['#a9c6e2', '#e1eef8', '#e1eef8'], strokes: ['#86a9cc', '#8fb4d2', '#8fb4d2'], frozen: true, note: 'Video frames are encoded by a frozen VAE and embedded into tokens.' },
      { id: 'action', label: 'Action', title: 'Action encoder', tokens: ['#f8e1e9', '#f8e1e9', '#f8e1e9'], strokes: ['#d6a0b6', '#d6a0b6', '#d6a0b6'], note: 'Trainable action encoder: 32D latent actions in human pretraining, 80D robot actions in post-training.' },
      { id: 'state', label: 'State', title: 'State encoder', tokens: ['#d5c9ea'], strokes: ['#a994cf'], note: 'Trainable state encoder: a 1D dummy state in human pretraining, 45D proprioception in post-training.' },
      { id: 'text', label: 'Instruction + image', title: 'Text / CLIP', tokens: ['#dfe4ea', '#dfe4ea', '#dfe4ea'], strokes: ['#aab6c3', '#aab6c3', '#aab6c3'], frozen: true, cross: true, note: 'Frozen text and CLIP encoders condition the DiT on the instruction and a reference image through cross-attention.' },
    ];
    const metrics = mobile ? { boxW: 236, boxH: 52, label: 22, box: 34, token: 18, tokenY: 98 } : { boxW: compact ? 184 : 172, boxH: 36, label: 18, box: 30, token: 14, tokenY: compact ? 70 : 80 };
    encoders.forEach((encoder, i) => {
      const cx = mobile ? [170, 430][i % 2] : dit.x + dit.width * (i + .5) / 4;
      const top = mobile ? p.y + 96 + Math.floor(i / 2) * 140 : p.y + (compact ? 46 : 78);
      const group = element('g', { 'data-node': `encoder-${encoder.id}` }, g);
      element('title', {}, group).textContent = encoder.note;
      label(group, encoder.label, cx, top + metrics.label, { class: 'wd-enc-label', 'text-anchor': 'middle' });
      const bx = cx - metrics.boxW / 2, by = top + metrics.box;
      rect(group, bx, by, metrics.boxW, metrics.boxH, { rx: mobile ? 16 : 12, fill: encoder.frozen ? '#f4f7fb' : '#fdfbff', stroke: encoder.frozen ? '#c4d2e2' : '#d3cbe6', ...(encoder.frozen ? { 'stroke-dasharray': '4 4' } : {}) });
      label(group, encoder.title, cx, by + metrics.boxH / 2 + (mobile ? 7 : 5), { class: 'wd-enc-box', 'text-anchor': 'middle' });
      if (encoder.frozen) {
        const mark = createFrozenMark(group, { x: bx - (mobile ? 13 : 9), y: by - (mobile ? 18 : 13), size: mobile ? 40 : 28, variant: 'glassSnowflake' });
        mark.render({ still: true });
        staticMarks.push(mark);
      }
      const pitch = metrics.token + (mobile ? 5 : 4), span = encoder.tokens.length * pitch - (pitch - metrics.token);
      encoder.tokens.forEach((fill, j) => element('rect', { x: cx - span / 2 + j * pitch, y: top + metrics.tokenY, width: metrics.token, height: metrics.token, rx: metrics.token * .24, fill, stroke: encoder.strokes[j], 'stroke-width': 1 }, group));
      if (encoder.cross && !compact) label(group, 'cross-attn', cx + span / 2 + (mobile ? 12 : 10), top + metrics.tokenY + metrics.token - (mobile ? 3 : 2), { class: 'wd-quiet' });
      if (!mobile) wire(g, `M${cx} ${top + metrics.tokenY + metrics.token + 4} V${dit.y - 3}`, 2, { id: `${encoder.id}-to-dit` });
    });
    const center = dit.x + dit.width / 2;
    if (mobile) wire(g, `M${center} ${p.y + 360} V${dit.y - 3}`, 2, { id: 'inputs-to-model' });
    const core = element('g', { 'data-node': 'core' }, g);
    rect(core, dit.x + 3, dit.y + 5, dit.width, dit.height, { fill: '#b8c7df', 'fill-opacity': '.13', stroke: 'none', rx: 21 });
    rect(core, dit.x, dit.y, dit.width, dit.height, { fill: '#fbfcff', stroke: '#b7c7dc', rx: 21 });
    routingVisual = createRoutingVisual(core, { prefix, x: dit.x, y: dit.y, mobile, compact, spread: compact && !mobile ? dit.width - ROUTING_SIZE.desktop.width : 0, onMode: mode => { routeMode = mode; render(last); onRouteMode?.(mode); } });
    const bottom = dit.y + dit.height;
    if (mobile) {
      const headY = bottom + 40, lossY = headY + 106;
      box(g, 'video-head', 50, headY, 236, 70, 'Video head', '', { fill: '#f1f7fa' });
      box(g, 'action-decoder', 314, headY, 236, 70, 'Action decoder', '', { fill: '#f6f1fa' });
      box(g, 'loss', 120, lossY, 360, 64, 'Flow-matching loss', compact ? '' : 'video + action', { fill: '#f7f9fc', stroke: '#d2deeb' });
      [168, 432].forEach((x, i) => {
        wire(g, `M${x} ${bottom + 1} V${headY - 3}`, 2, { id: i ? 'action-prediction' : 'video-prediction' });
        wire(g, `M${x} ${headY + 71} V${lossY - 3}`, 2, { id: i ? 'action-loss' : 'video-loss' });
      });
    } else {
      const headY = bottom + (compact ? 12 : 32), mid = headY + 24, video = p.x + 64, loss = p.x + (p.w - 280) / 2, action = p.x + p.w - 244;
      box(g, 'video-head', video, headY, 180, 48, 'Video head', '', { fill: '#f1f7fa' });
      box(g, 'loss', loss, headY, 280, 48, 'Flow-matching loss', compact ? '' : 'video + action', { fill: '#f7f9fc', stroke: '#d2deeb' });
      box(g, 'action-decoder', action, headY, 180, 48, 'Action decoder', '', { fill: '#f6f1fa' });
      wire(g, `M${video + 90} ${bottom + 1} V${headY - 3}`, 2, { id: 'video-prediction' });
      wire(g, `M${action + 90} ${bottom + 1} V${headY - 3}`, 2, { id: 'action-prediction' });
      wire(g, `M${video + 181} ${mid} H${loss - 3}`, 2, { id: 'video-loss' });
      wire(g, `M${action - 1} ${mid} H${loss + 283}`, 2, { id: 'action-loss' });
    }
    return dit;
  }
  function drawTokenBars(g, x, y, width) {
    const height = mobile ? 180 : 124, pad = mobile ? 18 : 16;
    const block = element('g', { 'data-node': 'action-only-policy', role: 'img', 'aria-label': 'Action-only inference updates 25 tokens per DiT pass instead of 465 in joint mode, 94.6% fewer. Mean server-side latency falls from 751 ms to 260 ms, a 2.9× speedup on one RTX 5090.' }, g);
    element('title', {}, block).textContent = 'Token counts are for the default input size. Latency is mean server-side inference latency on one RTX 5090 with otherwise identical settings.';
    rect(block, x, y, width, height, { rx: 16, fill: '#edf6f1', stroke: '#bfd9cb' });
    const head = label(block, 'Action-only inference', x + pad, y + (mobile ? 38 : 27), { class: 'wd-vector-title' });
    head.style.fontWeight = '600';
    label(block, compact ? 'Tokens / DiT pass' : 'tokens per DiT pass', x + width - pad, y + (mobile ? 38 : 27), { class: 'wd-quiet', 'text-anchor': 'end' });
    const barX = x + (mobile ? 150 : 100), barW = width - (mobile ? 220 : 154), barH = mobile ? 22 : 15, inset = 2;
    const kept = mobile ? 14 : 10, rowY = mobile ? [y + 56, y + 90] : [y + 40, y + 63];
    const rows = ['Joint', 'Action-only'].map((name, i) => {
      const top = rowY[i], baseline = top + barH / 2 + (mobile ? 6 : 4.5), videoX = barX + inset + kept + 2, videoW = barW - kept - inset * 2 - 2;
      const row = element('g', { 'data-token-row': i ? 'action-only' : 'joint', 'data-tokens': i ? 25 : 465 }, block);
      const caption = label(row, name, x + pad, baseline, { class: 'wd-bar-label' });
      if (i) { caption.style.fontWeight = '600'; caption.style.fill = '#497964'; }
      element('rect', { x: barX, y: top, width: barW, height: barH, rx: barH / 3, fill: '#ffffff', 'fill-opacity': .85, stroke: i ? '#a9cbbb' : '#c9d6e2', 'stroke-width': 1 }, row);
      element('rect', { x: barX + inset, y: top + inset, width: kept, height: barH - inset * 2, rx: 3, fill: '#f0c3d2' }, row);
      if (i) element('rect', { x: videoX, y: top + inset, width: videoW, height: barH - inset * 2, rx: 3, fill: 'none', stroke: '#9dbfb0', 'stroke-width': 1, 'stroke-dasharray': '3 3' }, row);
      const fill = element('rect', { x: videoX, y: top + inset, width: videoW, height: barH - inset * 2, rx: 3, fill: '#cfe2f1' }, row);
      const note = label(row, compact ? '' : i ? '94.6% fewer' : 'future video', videoX + videoW / 2, baseline - .5, { class: 'wd-bar-note', 'text-anchor': 'middle' });
      if (i) note.style.fill = '#497964';
      const value = label(row, i ? '25' : '465', x + width - pad, baseline + .5, { class: 'wd-bar-value', 'text-anchor': 'end' });
      return { fill, note, value, videoW };
    });
    const ruleY = y + (mobile ? 128 : 88), lineY = y + (mobile ? 160 : 110);
    element('path', { d: `M${x + pad} ${ruleY} H${x + width - pad}`, stroke: '#cfe3d8', 'stroke-width': 1 }, block);
    label(block, '2.9× faster', x + pad, lineY, { class: 'wd-speedup' });
    label(block, '751 → 260 ms mean latency', x + width - pad, lineY, { class: mobile ? 'wd-small' : 'wd-quiet', 'text-anchor': 'end' });
    tokenBars = { ...rows[1], shown: '' };
    return height;
  }
  function drawDeployment() {
    const g = panel(3), p = layout.parts[3], video = layout.videos.execution;
    const inset = compact && !mobile ? 20 : 24;
    const x = mobile ? 60 : p.x + inset, width = mobile ? 480 : p.w - inset * 2, center = x + width / 2;
    const observationY = p.y + (mobile ? 100 : compact ? 60 : 76), observationH = mobile ? 60 : 38;
    const blockY = p.y + (mobile ? 196 : compact ? 112 : 132);
    const input = box(g, 'observed-context', x, observationY, width, observationH, 'Observations · Instruction · Robot state', '', { fill: '#f4f8f6', stroke: '#d2e2d9' });
    input.querySelector('text').style.fontSize = mobile ? '23px' : '16px';
    element('title', {}, input).textContent = 'Observed head-camera frames and retained visual history, a language instruction, and the current 45D proprioceptive state condition action-only inference.';
    wire(g, `M${center} ${observationY + observationH + 2} V${blockY - 3}`, 3, { id: 'context-to-policy' });
    const blockBottom = blockY + drawTokenBars(g, x, blockY, width);
    const chunkY = p.y + (mobile ? 444 : compact ? 268 : 294);
    wire(g, `M${center} ${blockBottom + 2} V${chunkY - (mobile ? 27 : 24)}`, 3, { id: 'policy-to-chunk' });
    const chunk = element('g', { 'data-node': 'chunk', 'data-actions': '24', 'data-replan-stride': '12', role: 'img', 'aria-label': 'Real-time chunking: 24-action prediction windows advance by 12 actions and overlap by 50%. Execution continues while a new chunk is predicted; the ready chunk takes over at the current time, without restarting. Animation timing is illustrative.' }, g);
    element('title', {}, chunk).textContent = '24-action windows, 12-action stride, 50% prediction overlap. The line marks the current execution time; rows alternate as ready chunks take over. Guidance decays across the overlap. Inference delay is illustrative, not measured.';
    label(chunk, compact ? 'Real-time chunking' : 'RTC · 24-action chunks', center, chunkY, { class: 'wd-vector-title', 'text-anchor': 'middle' });
    const chunkWidth = mobile ? 438 : compact ? p.w - 48 : 318;
    const pitch = chunkWidth / 36, cellW = pitch - (mobile ? 3 : 2);
    const startX = center - chunkWidth / 2;
    const rowY = [chunkY + (mobile ? 20 : 15), chunkY + (mobile ? 48 : 37)];
    const componentH = mobile ? 5 : 3.8, componentGap = mobile ? 1.4 : 1.1;
    const rowH = componentH * 3 + componentGap * 2;
    const localDefs = element('defs', {}, chunk);
    const clip = element('clipPath', { id: `${prefix}-rtc-clip` }, localDefs);
    element('rect', { x: startX, y: rowY[0] - 5, width: chunkWidth, height: rowY[1] - rowY[0] + rowH + 10, rx: 4 }, clip);
    const window = element('g', { 'clip-path': `url(#${prefix}-rtc-clip)` }, chunk);
    const overlap = element('rect', { x: startX, y: rowY[0] - 4, width: pitch * 12, height: rowY[1] - rowY[0] + rowH + 8, rx: 6, fill: '#c6ded4', 'fill-opacity': .2, 'data-rtc-overlap': 'true' }, window);
    // Recycle offscreen horizons, not the execution clock. Rows alternate so the
    // next prediction's prefix aligns exactly with the previous window's tail.
    const strips = Array.from({ length: 4 }, () => {
      const strip = element('g', { 'data-rtc-window': '' }, window);
      const cells = [];
      for (let i = 0; i < 24; i++) {
        const cell = element('g', { 'data-action-step': i + 1 }, strip);
        element('rect', { x: i * pitch, y: 0, width: cellW, height: rowH, rx: 2.5, fill: '#a7c9b9', 'fill-opacity': .95, stroke: '#ffffff', 'stroke-opacity': .7, 'stroke-width': .6 }, cell);
        cells.push(cell);
      }
      return { strip, cells };
    });
    const cursorX = startX + pitch * 12;
    element('path', { d: `M${cursorX} ${rowY[0] - 4} V${rowY[1] + rowH + 4}`, stroke: '#75a894', 'stroke-width': 1.4, 'stroke-linecap': 'round', opacity: .65, 'data-rtc-playhead': 'true' }, chunk);
    const dot = element('circle', { cx: cursorX, cy: rowY[0] + rowH / 2, r: mobile ? 4.5 : 3.3, fill: '#6c9e8b', stroke: '#ffffff', 'stroke-width': 1.3, 'data-rtc-executing': 'true' }, chunk);
    rtc = { chunk, strips, overlap, dot, startX, pitch, rowY, rowH };
    const vectorY = p.y + (mobile ? 544 : compact ? 330 : 365), vectorH = mobile ? 72 : 58;
    actionVector(g, 'deployment-action', x, vectorY, width, vectorH);
    wire(g, `M${center} ${rowY[1] + rowH + 5} V${vectorY - 5}`, 3, { id: 'chunk-to-vector' });
    const controlsY = p.y + (mobile ? 664 : compact ? 402 : 462);
    const controlsH = mobile ? 60 : compact ? 38 : 44;
    const controlsW = mobile ? 226 : 176;
    const sonicX = x + width - controlsW;
    const directCenter = x + controlsW / 2, sonicCenter = sonicX + controlsW / 2;
    const bottom = vectorY + vectorH;
    wire(g, `M${sonicCenter} ${bottom + 1} V${controlsY - 3}`, 3, { id: 'body-to-sonic' });
    box(g, 'sonic-control', sonicX, controlsY, controlsW, controlsH, 'SONIC controller', compact ? '' : 'Body joints', { fill: '#eff7f2' });
    wire(g, `M${directCenter} ${bottom + 1} V${video.y - 4}`, 3, { id: 'direct-to-execution' });
    wire(g, `M${sonicCenter} ${controlsY + controlsH + 1} V${video.y - 4}`, 3, { id: 'sonic-to-execution' });
    label(g, '30 Hz command stream', center, video.y - (mobile ? 15 : compact ? 8 : 10), { class: 'wd-quiet', 'text-anchor': 'middle' });
    videoSlot(g, 'execution');
  }
  function drawConnections(dit) {
    const g = element('g', { 'data-node': 'architecture-connections', 'aria-hidden': 'true' }, root);
    const [pre, post, model, deploy] = layout.parts;
    if (mobile) {
      const transferX = pre.x + pre.w / 2, entry = dit.y + 60;
      wire(g, `M${transferX} ${pre.y + pre.h + 3} V${post.y - 5}`, 1, { id: 'pretrained-weights', owners: [0, 1], opacity: .6 });
      label(g, 'Pretrained weights', transferX + 16, (pre.y + pre.h + post.y) / 2 + 4, { class: 'wd-quiet' });
      wire(g, `M542 443 H570 Q588 443 588 461 V${entry - 12} Q588 ${entry} 576 ${entry} H${dit.x + dit.width + 3}`, 0, { id: 'latent-to-model', owners: [0, 2], opacity: .42 });
      wire(g, `M542 1005 H566 Q588 1005 588 1027 V${entry}`, 1, { id: 'robot-to-model', owners: [1, 2], opacity: .42 });
      wire(g, `M300 ${model.y + model.h + 3} V${deploy.y - 5}`, 3, { id: 'trained-model-to-deployment', owners: [2, 3], opacity: .6 });
      return;
    }
    const middle = (pre.x + pre.w + post.x) / 2, weightsY = pre.y + pre.h / 2 + 12;
    wire(g, `M${pre.x + pre.w + 4} ${weightsY} H${post.x - 5}`, 1, { id: 'pretrained-weights', owners: [0, 1], opacity: .6 });
    label(g, 'Pretrained', middle, weightsY - 30, { class: 'wd-quiet', 'text-anchor': 'middle' });
    label(g, 'weights', middle, weightsY - 13, { class: 'wd-quiet', 'text-anchor': 'middle' });
    const gapY = (pre.y + pre.h + model.y) / 2 + 4, latentX = pre.x + 220, robotX = post.x + 65;
    wire(g, `M${latentX} ${pre.y + pre.h + 3} V${model.y - 5}`, 0, { id: 'latent-to-model', owners: [0, 2] });
    label(g, 'Latent-action targets', latentX + 14, gapY, { class: 'wd-quiet' });
    wire(g, `M${robotX} ${post.y + post.h + 3} V${model.y - 5}`, 1, { id: 'robot-to-model', owners: [1, 2] });
    label(g, 'Robot actions · state', robotX - 14, gapY, { class: 'wd-quiet', 'text-anchor': 'end' });
    const deployY = routingVisual.anchors.actionLaneY;
    wire(g, `M${dit.x + dit.width + 2} ${deployY} H${deploy.x - 4}`, 3, { id: 'trained-model-to-deployment', owners: [2, 3] });
    label(g, 'deploy', (model.x + model.w + deploy.x) / 2, deployY - 10, { class: 'wd-quiet', 'text-anchor': 'middle' });
  }
  function build() {
    routingVisual?.destroy();
    routingVisual = null;
    frozenMark?.destroy();
    frozenMark = null;
    staticMarks.forEach(mark => mark.destroy());
    staticMarks = [];
    root?.remove();
    parts = []; flows = []; rtc = null; tokenBars = null;
    previousFocus = Symbol();
    layout = currentGeometry();
    delete svg.dataset.outputView;
    svg.setAttribute('viewBox', layout.viewBox.join(' '));
    svg.dataset.mobile = String(mobile);
    root = element('g', {}, svg);
    drawPretrain(); drawPosttrain();
    const dit = drawModel();
    drawDeployment(); drawConnections(dit);
  }
  function render({ focus = null, time = 0, still = false } = {}) {
    if (destroyed) return;
    if (![0, 1, 2, 3].includes(focus)) focus = null;
    last = { focus, time, still };
    svg.dataset.focus = focus === null ? 'overview' : METHOD_PARTS[focus].key;
    if (focus !== previousFocus) {
      parts.forEach(({ group, background }, i) => {
        const active = focus === i;
        group.dataset.emphasis = focus === null ? 'overview' : active ? 'active' : 'context';
        // Keep focused contents fully opaque; tint and outline carry the emphasis.
        group.style.opacity = focus === null || active ? '1' : '.82';
        group.setAttribute('aria-pressed', String(active));
        background.style.fill = `url(#${prefix}-panel-${i}${active ? '-active' : ''})`;
        background.style.stroke = active ? PANEL_ACCENTS[i] : '#dce4ed';
        background.style.strokeWidth = active ? '2.2' : '1';
      });
      previousFocus = focus;
    }
    flows.forEach((flow, i) => {
      const active = focus === null || flow.owners.includes(focus);
      flow.group.style.opacity = active ? '1' : '.5';
      const moving = active && !still && flow.animate;
      flow.dot.style.opacity = moving ? '.8' : '0';
      if (!moving) return;
      flow.length ??= flow.path.getTotalLength();
      const progress = sampleMethodFlow(time, i);
      const point = flow.path.getPointAtLength(flow.length * progress);
      flow.dot.setAttribute('cx', point.x);
      flow.dot.setAttribute('cy', point.y);
    });
    // Compact overview: section emphasis does not change the explicit routing mode.
    const mode = !compact && focus === 3 ? 'infer' : routeMode;
    svg.dataset.routingView = mode;
    if(compact && svg.dataset.outputView!==mode){
      svg.dataset.outputView=mode;
      root.querySelectorAll('[data-node="loss"], [data-link="video-loss"], [data-link="action-loss"]').forEach(n=>{n.style.display=mode==='infer'?'none':''});
      const videoLabel=root.querySelector('[data-node="video-head"] text'),actionLabel=root.querySelector('[data-node="action-decoder"] text');
      videoLabel.textContent=mode==='infer'?'Video · joint only':'Video head';
      actionLabel.textContent=mode==='infer'?'Actions · both modes':'Action decoder';
      videoLabel.style.fontSize=actionLabel.style.fontSize=mode==='infer'?(mobile?'20px':'14px'):'';
    }
    routingVisual?.render({ time, still, active: compact || focus === null || focus >= 2, mode });
    if (tokenBars) {
      // Future-video tokens leave the action-only pass; counts follow the bar.
      const phase = !still && (focus === null || focus === 3) ? (time % 9000) / 9000 : .5;
      const ease = value => value * value * (3 - 2 * value);
      const refill = phase >= .9 ? ease((phase - .9) / .1) : 0;
      const present = phase < .12 ? 1 : phase < .3 ? 1 - ease((phase - .12) / .18) : 0;
      const share = Math.max(present, refill);
      tokenBars.fill.setAttribute('width', (tokenBars.videoW * (phase >= .9 ? 1 : present)).toFixed(2));
      tokenBars.fill.setAttribute('opacity', (phase >= .9 ? refill : 1).toFixed(3));
      tokenBars.note.setAttribute('opacity', (1 - share).toFixed(3));
      const tokens = String(Math.round(25 + 440 * share));
      if (tokens !== tokenBars.shown) { tokenBars.shown = tokens; tokenBars.value.textContent = tokens; }
    }
    frozenMark?.render({ time, still: still || (focus !== null && focus !== 0) });
    if (rtc) {
      const moving = !still && (focus === null || focus === 3);
      const frame = sampleRTCExecution(moving ? time : 1200);
      const { world, launched, active, stride, delaySteps } = frame;
      const viewportStart = world - stride;
      rtc.chunk.setAttribute('data-active-window', active);
      rtc.chunk.setAttribute('data-active-step', frame.activeStep.toFixed(3));
      rtc.chunk.setAttribute('data-world-step', world.toFixed(3));
      rtc.strips.forEach(({ strip, cells }, j) => {
        const index = launched - 2 + j, start = index * stride, age = world - start;
        const row = index % 2;
        const ready = Math.min(1, Math.max(0, age / delaySteps));
        strip.setAttribute('data-rtc-window', index);
        strip.setAttribute('data-world-start', start);
        strip.setAttribute('data-rtc-row', row);
        strip.setAttribute('data-state', index === active ? 'executing' : age < delaySteps ? 'predicting' : 'superseded');
        strip.setAttribute('transform', `translate(${rtc.startX + (start - viewportStart) * rtc.pitch} ${rtc.rowY[row]})`);
        strip.setAttribute('opacity', age < 0 ? '0' : String(.2 + .8 * ready));
        cells.forEach((cell, i) => {
          const step = start + i;
          const executed = step >= start + delaySteps && step < start + stride + delaySteps && step < world;
          // Superseded tail and latency-prefix were not executed from this chunk.
          cell.style.opacity = executed ? '.42' : index < active || step < world ? '.19' : '1';
        });
      });
      const readyAt = active * stride + delaySteps;
      const transfer = Math.min(1, Math.max(0, (world - readyAt) / 1.2));
      const eased = transfer * transfer * (3 - 2 * transfer);
      const previousRow = (active - 1) % 2, nextRow = active % 2;
      rtc.dot.setAttribute('cy', rtc.rowY[previousRow] + (rtc.rowY[nextRow] - rtc.rowY[previousRow]) * eased + rtc.rowH / 2);
      rtc.overlap.setAttribute('x', rtc.startX + (launched * stride - viewportStart) * rtc.pitch);
    }
  }
  function resize() {
    if (destroyed) return;
    const next = !desktopOnly && window.matchMedia('(max-width: 760px)').matches;
    const nextScale = getHorizontalScale();
    if (next !== mobile || Math.abs(nextScale - horizontalScale) > .001) {
      mobile = next; horizontalScale = nextScale; build(); render(last);
    }
    return layout;
  }
  build();
  render(last);
  return { render, resize, getLayout: () => layout, destroy() { destroyed = true; routingVisual?.destroy(); frozenMark?.destroy(); staticMarks.forEach(mark => mark.destroy()); root?.remove(); svg.remove(); } };
}
