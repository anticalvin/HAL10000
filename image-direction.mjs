/** Local image output policy. No inference provider, remote call, or extra model weights. */
export const NATIVE_IMAGE_SIZE = 512;
export const EXPORT_IMAGE_SIZE = 1024;
const MAX_SEED = 0xffffffff;
const seedTail = /(?:^|[\s,;])seed\s*(?:[:=]\s*)?(\d+)\s*[.!?]?\s*$/i;

export function splitImagePrompt(input) {
  const value = String(input ?? '').trim();
  const match = seedTail.exec(value);
  const seed = match ? Number(match[1]) : null;
  if (match && (!Number.isSafeInteger(seed) || seed < 0 || seed > MAX_SEED)) {
    throw new RangeError('Seed must be a whole number from 0 to 4294967295.');
  }
  const text = (match ? value.slice(0, match.index).trimEnd().replace(/[,;]\s*$/, '') : value).trim();
  return { text, seed };
}

export function prepareImageRequest(input, randomSeed = () => crypto.getRandomValues(new Uint32Array(1))[0]) {
  const { text, seed: supplied } = splitImagePrompt(input);
  const seed = supplied ?? randomSeed();
  if (!text) throw new Error('Describe an image first.');
  if (!Number.isInteger(seed) || seed < 0 || seed > MAX_SEED) throw new RangeError('Invalid image seed.');
  return { text, seed, request: `${text} seed ${seed}` };
}

// A free-form rewrite can contradict these instructions even if the source text is retained.
export function protectImageConstraints(text) {
  return /["“”]|#(?:[\da-f]{3}){1,2}\b|\b(?:only|exactly|no|not|without|avoid|must|left|right|beside|behind|between|foreground|background|above|below|centered|centred|in front|next to|count|two|three|four|five|[2-9])\b/i.test(text);
}
export function imagePromptHint(text) {
  return /^\s*(?:yourself|HAL(?:10000)?)(?:\s*[.!?])?$/i.test(text)
    ? text + ', circular black computer lens, red central light, dark metal housing' : text;
}

const ART_COLORS = {
  red: '#fa674d', orange: '#ffac58', yellow: '#ffe177', gold: '#e8ba53', green: '#7edf9e',
  teal: '#62ddcd', cyan: '#69d9ed', blue: '#719dff', violet: '#ad98ff', purple: '#b288ff',
  pink: '#f597c9', magenta: '#f288bb', white: '#f3eee7', ivory: '#efe5c9',
};

export function abstractArtSpec(text, seed) {
  const named = [...String(text).toLowerCase().matchAll(/#[\da-f]{6}\b|\b[a-z]+\b/g)]
    .map(([word]) => word[0] === '#' ? word : ART_COLORS[word]).filter(Boolean);
  const inks = [...new Set(named)].slice(0, 3);
  if (!inks.length) inks.push('#d7ded9', '#77a7ff');
  if (inks.length === 1) inks.push('#e8e6df');
  const motif = /\b(?:orbital|concentric|rings|circle|radial)\b/i.test(text) ? 'orbit'
    : /\b(?:tiles|grid|geometric)\b/i.test(text) ? 'grid' : 'ribbon';
  return { seed, motif, inks, width: EXPORT_IMAGE_SIZE, height: EXPORT_IMAGE_SIZE };
}

/** A recognizably procedural, seeded study. It is not a fallback photo generator. */
export function renderAbstractStudy(canvas, { text, seed }) {
  const spec = abstractArtSpec(text, seed);
  const { width: w, height: h, inks, motif } = spec;
  canvas.width = w; canvas.height = h;
  const g = canvas.getContext('2d');
  if (!g) throw Error('Canvas unavailable.');
  let state = seed >>> 0;
  const rand = () => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) + .5) / 4294967296;
  const tau = Math.PI * 2;
  const bg = g.createRadialGradient(w * .5, h * .43, 25, w / 2, h / 2, w * .72);
  bg.addColorStop(0, '#222734'); bg.addColorStop(1, '#0b0e15');
  g.fillStyle = bg; g.fillRect(0, 0, w, h);
  g.lineCap = 'round';
  g.strokeStyle = '#e6eaff'; g.globalAlpha = .1; g.lineWidth = 1;
  g.strokeRect(66.5, 66.5, w - 133, h - 133);
  for (let i = 1; i < 8; i++) { const v = 67 + i * (w - 134) / 8; g.beginPath(); g.moveTo(v,67); g.lineTo(v,h-67); g.moveTo(67,v); g.lineTo(w-67,v); g.stroke(); }
  g.save();
  g.beginPath(); g.rect(81, 81, w - 162, h - 162); g.clip();
  if (motif === 'grid') {
    for (let y = 0; y < 7; y++) for (let x = 0; x < 7; x++) {
      const c = 182 + 110 * x, d = 182 + 110 * y, r = 17 + rand() * 28;
      g.strokeStyle = inks[(x+y)%inks.length]; g.lineWidth = x === y ? 3.4 : 1.6;
      g.globalAlpha = x === y || rand() > .55 ? .91 : .43;
      g.beginPath(); g.arc(c, d, r, rand()*.8, tau - .4); g.stroke();
      g.beginPath(); g.moveTo(c-r/2,d+r/3);g.lineTo(c+r/2,d-r/3);g.stroke();
    }
  } else if (motif === 'orbit') {
    const sx = w * (.48 + rand() * .045), sy = h * (.48 + rand() * .045);
    for (let i = 0; i < 40; i++) {
      const t = i/39, r = 76 + t * 338, phase = t * 1.8 + rand() * .11;
      g.strokeStyle = inks[Math.floor(i/12)%inks.length]; g.lineWidth = i%7 === 0 ? 4 : 1.65;
      g.globalAlpha = .41 + .52 * t;
      g.beginPath(); g.ellipse(sx + Math.sin(t*tau) * 29, sy + Math.cos(t*tau) * 21, r, r*(.86+rand()*.022), -.22, phase, phase+tau-.29-.32*t); g.stroke();
    }
  } else {
    const phase = rand() * 2, stride = w / 98;
    for (let i = -12; i < 86; i++) {
      const t = i/74, col = Math.max(0,Math.floor(t*inks.length));
      const x = 132+i*stride, y = h*(.27+.1*Math.sin(t*5+phase));
      g.strokeStyle = inks[col%inks.length]; g.globalAlpha = i%9===0 ? .91 : .55;
      g.lineWidth = i%9===0 ? 3.5 : 1.6;
      g.beginPath(); g.moveTo(x, h-94);g.bezierCurveTo(w*.16 + x*.62,y+84,w*.96 - x*.54,y-113,x+110,116);g.stroke();
    }
  }
  g.restore();
  g.globalAlpha = .89; g.fillStyle = inks[0];g.strokeStyle = inks[0];g.lineWidth = 1.7;
  for(const [x,y] of [[94,94],[w-94,94],[94,h-94],[w-94,h-94]]) {
    g.beginPath();g.moveTo(x-8,y);g.lineTo(x+8,y);g.moveTo(x,y-8);g.lineTo(x,y+8);g.stroke();
  }
  g.globalAlpha = 1;
  return spec;
}

// Gentle luminance-only finishing after resampling: don't add chroma noise, clip alpha,
// or create overshoot beyond the immediate neighborhood. Input size is capped before allocating.
export function finishEnlargedPixels(data, width, height) {
  if (!(data instanceof Uint8ClampedArray) || !Number.isInteger(width) || !Number.isInteger(height) ||
      width < 3 || height < 3 || width > EXPORT_IMAGE_SIZE || height > EXPORT_IMAGE_SIZE ||
      data.length !== width * height * 4) throw new RangeError('Invalid local PNG dimensions.');
  const src = new Uint8ClampedArray(data);
  const row = width * 4, luma = i => (54 * src[i] + 183 * src[i+1] + 19 * src[i+2]) / 256;
  let altered = 0;
  for (let y = 1; y < height - 1; y++) for (let x = 1; x < width - 1; x++) {
    const i = y * row + x * 4;
    if (src[i+3] !== 255 || src[i-1] !== 255 || src[i+7] !== 255 || src[i-row+3] !== 255 || src[i+row+3] !== 255) continue;
    const v = luma(i), dl = luma(i-4), dr = luma(i+4), du = luma(i-row), dd = luma(i+row);
    const high = v - (dl + dr + du + dd)/4;
    if (Math.abs(high) < 1.8 || Math.abs(high) > 32) continue;
    const correction = Math.sign(high) * Math.min(5, (Math.abs(high)-1.4)*.38);
    let changed = false;
    for (let c = 0; c < 3; c++) {
      const k = i + c;
      const lo = Math.min(src[k],src[k-4],src[k+4],src[k-row],src[k+row]), hi = Math.max(src[k],src[k-4],src[k+4],src[k-row],src[k+row]);
      const out = Math.min(hi,Math.max(lo,src[k]+correction));
      data[k] = out; changed ||= data[k] !== src[k];
    }
    altered += Number(changed);
  }
  return altered;
}

export function canvasPng(canvas) {
  return new Promise((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(Error('PNG encoding failed.')), 'image/png'));
}

/** Native 512-pixel source -> real 1024-pixel PNG, on explicit user action only. */
export async function localImageExport(image, makeCanvas = () => document.createElement('canvas')) {
  const w = image.naturalWidth || image.width, h = image.naturalHeight || image.height;
  if (w !== NATIVE_IMAGE_SIZE || h !== NATIVE_IMAGE_SIZE) throw Error('Local 2× export needs a native 512 × 512 image.');
  const canvas = makeCanvas();
  try {
    canvas.width = canvas.height = EXPORT_IMAGE_SIZE;
    const g = canvas.getContext('2d', { willReadFrequently: true });
    if (!g) throw Error('Canvas unavailable.');
    g.imageSmoothingEnabled = true;g.imageSmoothingQuality = 'high';
    g.drawImage(image,0,0,EXPORT_IMAGE_SIZE,EXPORT_IMAGE_SIZE);
    const pixels = g.getImageData(0,0,EXPORT_IMAGE_SIZE,EXPORT_IMAGE_SIZE);
    const altered = finishEnlargedPixels(pixels.data,EXPORT_IMAGE_SIZE,EXPORT_IMAGE_SIZE);
    if (altered) g.putImageData(pixels,0,0);
    return { blob: await canvasPng(canvas), size: EXPORT_IMAGE_SIZE, altered };
  } finally { canvas.width = canvas.height = 0; }
}
