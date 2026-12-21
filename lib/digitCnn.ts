// Hand-written forward pass for the 8x8 digit CNN exported by ml/train.py.
// No dependencies. Weights are flattened once into Float32Arrays.

type Nested = number[] | Nested[];

interface ConvJson {
  type: "conv2d";
  filters: number;
  kernel: [number, number];
  inputShape: [number, number, number];
  kernelWeights: Nested;
  bias: number[];
}
interface PoolJson { type: "maxpool2d"; pool: [number, number] }
interface DenseJson {
  type: "dense";
  units: number;
  activation: "relu" | "softmax";
  kernelWeights: number[][];
  bias: number[];
}
interface OtherJson { type: "flatten" | "dropout" }
export type LayerJson = ConvJson | PoolJson | DenseJson | OtherJson;
export interface DigitCnnJson { layers: LayerJson[]; inputShape: [number, number, number] }

type Step =
  | { kind: "conv"; kh: number; kw: number; cin: number; cout: number; w: Float32Array; b: Float32Array }
  | { kind: "pool"; ph: number; pw: number }
  | { kind: "dense"; nin: number; nout: number; w: Float32Array; b: Float32Array; relu: boolean; softmax: boolean };

function flatten(n: Nested, out: number[] = []): number[] {
  for (const v of n) {
    if (typeof v === "number") out.push(v);
    else flatten(v, out);
  }
  return out;
}

export class DigitCnn {
  private steps: Step[] = [];
  readonly size: number;

  constructor(json: DigitCnnJson) {
    this.size = json.inputShape[0];
    for (const l of json.layers) {
      if (l.type === "conv2d") {
        this.steps.push({
          kind: "conv", kh: l.kernel[0], kw: l.kernel[1],
          cin: l.inputShape[2], cout: l.filters,
          w: Float32Array.from(flatten(l.kernelWeights)), // HWIO order
          b: Float32Array.from(l.bias),
        });
      } else if (l.type === "maxpool2d") {
        this.steps.push({ kind: "pool", ph: l.pool[0], pw: l.pool[1] });
      } else if (l.type === "dense") {
        const nin = l.kernelWeights.length;
        this.steps.push({
          kind: "dense", nin, nout: l.units,
          w: Float32Array.from(flatten(l.kernelWeights)),
          b: Float32Array.from(l.bias),
          relu: l.activation === "relu", softmax: l.activation === "softmax",
        });
      }
      // flatten: data is already NHWC row-major, nothing to do. dropout: off at inference.
    }
  }

  /** pixels: Float32Array(64), values 0..1, row-major 8x8. Returns 10 probabilities. */
  predict(pixels: ArrayLike<number>): Float32Array {
    let h = this.size, w = this.size, c = 1;
    let x: Float32Array = Float32Array.from(pixels as ArrayLike<number>);
    for (const s of this.steps) {
      if (s.kind === "conv") {
        const out = new Float32Array(h * w * s.cout);
        const padY = (s.kh - 1) >> 1, padX = (s.kw - 1) >> 1;
        for (let y = 0; y < h; y++) {
          for (let xx = 0; xx < w; xx++) {
            const o = (y * w + xx) * s.cout;
            for (let oc = 0; oc < s.cout; oc++) out[o + oc] = s.b[oc];
            for (let ky = 0; ky < s.kh; ky++) {
              const iy = y + ky - padY;
              if (iy < 0 || iy >= h) continue;
              for (let kx = 0; kx < s.kw; kx++) {
                const ix = xx + kx - padX;
                if (ix < 0 || ix >= w) continue;
                const ib = (iy * w + ix) * c;
                const wb = (ky * s.kw + kx) * c * s.cout;
                for (let ic = 0; ic < c; ic++) {
                  const v = x[ib + ic];
                  if (v === 0) continue;
                  const wo = wb + ic * s.cout;
                  for (let oc = 0; oc < s.cout; oc++) out[o + oc] += v * s.w[wo + oc];
                }
              }
            }
            for (let oc = 0; oc < s.cout; oc++) if (out[o + oc] < 0) out[o + oc] = 0; // ReLU
          }
        }
        x = out; c = s.cout;
      } else if (s.kind === "pool") {
        const nh = Math.floor(h / s.ph), nw = Math.floor(w / s.pw);
        const out = new Float32Array(nh * nw * c);
        for (let y = 0; y < nh; y++) {
          for (let xx = 0; xx < nw; xx++) {
            for (let ch = 0; ch < c; ch++) {
              let m = -Infinity;
              for (let py = 0; py < s.ph; py++) {
                for (let px = 0; px < s.pw; px++) {
                  const v = x[((y * s.ph + py) * w + (xx * s.pw + px)) * c + ch];
                  if (v > m) m = v;
                }
              }
              out[(y * nw + xx) * c + ch] = m;
            }
          }
        }
        x = out; h = nh; w = nw;
      } else {
        const out = new Float32Array(s.nout);
        for (let o = 0; o < s.nout; o++) out[o] = s.b[o];
        for (let i = 0; i < s.nin; i++) {
          const v = x[i];
          if (v === 0) continue;
          const wb = i * s.nout;
          for (let o = 0; o < s.nout; o++) out[o] += v * s.w[wb + o];
        }
        if (s.relu) for (let o = 0; o < s.nout; o++) if (out[o] < 0) out[o] = 0;
        if (s.softmax) {
          let m = -Infinity;
          for (let o = 0; o < s.nout; o++) if (out[o] > m) m = out[o];
          let sum = 0;
          for (let o = 0; o < s.nout; o++) { out[o] = Math.exp(out[o] - m); sum += out[o]; }
          for (let o = 0; o < s.nout; o++) out[o] /= sum;
        }
        x = out;
      }
    }
    return x;
  }
}

export function argmax(a: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}
