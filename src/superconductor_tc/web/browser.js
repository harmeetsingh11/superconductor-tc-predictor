// In-browser predictor for the superconductor Tc demo (the free static site).
//
// It mirrors the Python package, so the page gives the same answers without a server:
//   parseFormula   <- formula.py         featurize   <- descriptors.py
//   tree models    <- the trained XGBoost models, exported by browser_export.py
//   contributions  <- XGBoost's exact TreeSHAP (the API's "Why this estimate")
//   predict/screen <- postprocess.py and predict.py (same JSON as POST /predict, /screen)
// XGBoost works in 32-bit floats, so comparisons and sums are rounded the same way here.
// tests/test_browser.py checks every function against the Python API.

export class FormulaError extends Error {}

// Python's str.split() whitespace, so "Y Ba2\u3000Cu3O7" is read exactly as in Python.
const WHITESPACE =
  /[\t\n\v\f\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/g;
const NUMBER = /[0-9]+(?:\.[0-9]*)?|\.[0-9]+/y;
const SYMBOL = /[A-Z][a-z]?/y;

const codePoints = (text) => Array.from(text).length;

export class TcPredictor {
  constructor(manifest, buffer) {
    if (manifest.format !== 2)
      throw new Error(`unsupported model format ${manifest.format}`);
    this.manifest = manifest;
    this.modelId = manifest.model_id;
    this.threshold = manifest.decision_threshold;
    this.atomicNumber = new Map(
      manifest.elements.map((symbol, i) => [symbol, i + 1]),
    );
    this.beyondRadon = new Set(manifest.elements_beyond_rn);
    this.seen = new Set(manifest.elements_seen_in_training);
    this.ironPartners = manifest.iron_partners;
    this.periods = Float64Array.from(manifest.periods);
    this.groups = Float64Array.from(manifest.groups);
    this.models = {};
    for (const [name, spec] of Object.entries(manifest.models)) {
      this.models[name] = loadTrees(spec, buffer);
    }
    this.rootMeans = treeMeans(this.models.regressor);
    const depth = maxDepth(this.models.regressor);
    this.path = newPath((depth + 3) * (depth + 4)); // room for one path copy per tree level
  }

  // ---- formula.py -----------------------------------------------------------------
  parseFormula(text) {
    if (typeof text !== 'string')
      throw new FormulaError(`formula must be a string, got ${typeof text}`);
    const formula = text.replace(WHITESPACE, '');
    const max = this.manifest.max_formula_length;
    if (!formula) throw new FormulaError('formula is empty');
    if (codePoints(formula) > max)
      throw new FormulaError(`formula is longer than ${max} characters`);
    const [counts, end] = this.#sequence(formula, 0);
    if (end !== formula.length) {
      const position = codePoints(formula.slice(0, end)) + 1;
      throw new FormulaError(
        `unexpected ')' at position ${position} in '${formula}'`,
      );
    }
    if (counts.size === 0)
      throw new FormulaError(`no elements found in '${formula}'`);
    return counts;
  }

  #sequence(formula, pos) {
    const counts = new Map();
    const add = (symbol, amount) =>
      counts.set(symbol, (counts.get(symbol) ?? 0) + amount);
    while (pos < formula.length && formula[pos] !== ')') {
      if (formula[pos] === '(') {
        const [inner, next] = this.#sequence(formula, pos + 1);
        pos = next;
        if (pos >= formula.length)
          throw new FormulaError(`missing ')' in '${formula}'`);
        if (inner.size === 0)
          throw new FormulaError(`empty parentheses in '${formula}'`);
        const [multiplier, after] = this.#amount(formula, pos + 1);
        pos = after;
        for (const [symbol, amount] of inner) add(symbol, amount * multiplier);
        continue;
      }
      SYMBOL.lastIndex = pos;
      const match = SYMBOL.exec(formula);
      if (match === null) {
        const char = String.fromCodePoint(formula.codePointAt(pos));
        const position = codePoints(formula.slice(0, pos)) + 1;
        throw new FormulaError(
          `unexpected character '${char}' at position ${position}`,
        );
      }
      const symbol = match[0];
      this.#checkSymbol(symbol);
      const [amount, after] = this.#amount(formula, pos + symbol.length);
      pos = after;
      add(symbol, amount);
    }
    return [counts, pos];
  }

  #amount(formula, pos) {
    NUMBER.lastIndex = pos;
    const match = NUMBER.exec(formula);
    if (match === null) return [1, pos];
    const amount = parseFloat(match[0]);
    if (!(amount > 0) || !Number.isFinite(amount)) {
      throw new FormulaError(`amounts must be positive, got '${match[0]}'`);
    }
    return [amount, pos + match[0].length];
  }

  #checkSymbol(symbol) {
    if (this.atomicNumber.has(symbol)) return;
    if (this.beyondRadon.has(symbol)) {
      throw new FormulaError(
        `element '${symbol}' is heavier than radon; the model only supports H to Rn`,
      );
    }
    throw new FormulaError(`unknown element symbol '${symbol}'`);
  }

  // ---- descriptors.py -------------------------------------------------------------
  family(counts) {
    if (counts.has('Cu') && counts.has('O')) return 'cuprate';
    if (counts.has('Fe') && this.ironPartners.some((p) => counts.has(p)))
      return 'iron-based';
    return 'other';
  }

  // Same operations as descriptors.py: exactly rounded sums (fsum) and the deterministic
  // logarithm, so the features are bit-for-bit those of the Python package.
  featurize(counts) {
    const n = this.manifest.elements.length;
    const vector = new Float64Array(n);
    for (const [symbol, amount] of counts)
      vector[this.atomicNumber.get(symbol) - 1] += amount;
    const total = fsum(vector);
    const fractions = vector.map((v) => v / total);
    const z = (i) => i + 1;
    const weighted = (values) => fsum(fractions.map((f, i) => f * values(i)));

    const zMean = weighted(z);
    const groupMean = weighted((i) => this.groups[i]);
    const zStd = Math.sqrt(weighted((i) => (z(i) - zMean) * (z(i) - zMean)));
    const groupStd = Math.sqrt(
      weighted(
        (i) => (this.groups[i] - groupMean) * (this.groups[i] - groupMean),
      ),
    );
    const present = [...fractions.keys()].filter((i) => fractions[i] > 0);
    const entropy = -fsum(
      present.map((i) => fractions[i] * deterministicLog(fractions[i])),
    );
    const family = this.family(counts);
    return Float64Array.from([
      ...fractions,
      present.length,
      zMean,
      zStd,
      z(present[0]),
      z(present[present.length - 1]),
      weighted((i) => this.periods[i]),
      groupMean,
      groupStd,
      entropy,
      Math.max(...fractions),
      family === 'cuprate' ? 1 : 0,
      family === 'iron-based' ? 1 : 0,
    ]);
  }

  // ---- the three models -------------------------------------------------------------
  rawOutputs(features) {
    const x = Float32Array.from(features); // XGBoost reads features as 32-bit floats
    const tc = sumTrees(this.models.regressor, x)[0];
    const quantiles = sumTrees(this.models.quantile, x).sort((a, b) => a - b); // as XGBoost does
    const margin = sumTrees(this.models.classifier, x)[0];
    return { tc, quantiles, margin, probability: sigmoid32(margin) };
  }

  // XGBoost's exact TreeSHAP for the regressor: one value per feature, then the baseline.
  contributions(features) {
    const x = Float32Array.from(features);
    const trees = this.models.regressor;
    const phi = new Float64Array(features.length + 1);
    phi[features.length] = trees.baseScore[0];
    for (let t = 0; t < trees.nTrees; t++) {
      treeShap(trees, trees.treeStart[t], x, phi, this.path);
      phi[features.length] += this.rootMeans[t];
    }
    return phi;
  }

  // ---- postprocess.py and predict.py ------------------------------------------------
  #build(formula, counts, features, explain) {
    const { tc: rawTc, quantiles, probability } = this.rawOutputs(features);
    const family = this.family(counts);
    const margins = this.manifest.intervals.margins;
    const margin = margins[family] ?? margins['*'];
    let low = quantiles[0] - margin,
      high = quantiles[1] + margin;
    if (low > high) low = high = (low + high) / 2; // a negative margin crossed the ends
    low = Math.max(low, 0);
    high = Math.max(high, 0);
    const tc = Math.max(rawTc, 0); // Tc cannot be negative
    low = Math.min(low, tc); // keep the point inside its interval
    high = Math.max(high, tc);

    const warnings = [];
    const unseen = [...counts.keys()].filter((s) => !this.seen.has(s)).sort();
    if (unseen.length) {
      warnings.push(
        `Contains element(s) never seen in training: ${unseen.join(', ')}. ` +
          'The prediction is an extrapolation and may be unreliable.',
      );
    }
    if (rawTc < 0) {
      warnings.push(
        `The model's raw estimate was negative (${pyFixed(rawTc, 1)} K) and was set to 0 K.`,
      );
    }

    let explanation = null;
    if (explain) {
      const phi = this.contributions(features);
      const n = features.length;
      const order = [...Array(n).keys()].sort(
        (a, b) => Math.abs(phi[b]) - Math.abs(phi[a]),
      );
      explanation = {
        baseline_k: round(phi[n], 2),
        top_contributions: order
          .slice(0, this.manifest.explanation_top_k)
          .map((j) => ({
            feature: this.manifest.feature_names[j],
            description: this.manifest.feature_descriptions[j],
            contribution_k: round(phi[j], 2),
          })),
      };
    }
    return {
      formula,
      family,
      tc_k: round(tc, 2),
      interval: {
        low_k: round(low, 2),
        high_k: round(high, 2),
        coverage: this.manifest.intervals.coverage,
      },
      above_77k: {
        probability: round(probability, 4),
        predicted: probability >= this.threshold,
        threshold: this.threshold,
      },
      explanation,
      warnings,
      model_id: this.modelId,
    };
  }

  /** Same JSON as POST /predict; throws FormulaError with the API's error message. */
  predict(formula) {
    if (typeof formula !== 'string' || formula.length === 0) {
      throw new FormulaError('String should have at least 1 character');
    }
    if (codePoints(formula) > this.manifest.max_formula_length) {
      throw new FormulaError(
        `String should have at most ${this.manifest.max_formula_length} characters`,
      );
    }
    const counts = this.parseFormula(formula);
    return this.#build(formula, counts, this.featurize(counts), true);
  }

  /** Same JSON as POST /screen: ranked by predicted Tc, unreadable formulas listed apart. */
  screen(formulas, explainTop = 10) {
    const { max_screen_formulas: maxFormulas, max_explained: maxExplained } =
      this.manifest;
    if (
      !Array.isArray(formulas) ||
      formulas.length < 1 ||
      formulas.length > maxFormulas
    ) {
      throw new FormulaError(`give between 1 and ${maxFormulas} formulas`);
    }
    if (!(explainTop >= 0 && explainTop <= maxExplained)) {
      throw new FormulaError(
        `explain_top must be between 0 and ${maxExplained}`,
      );
    }
    const valid = [],
      errors = [];
    for (const formula of formulas) {
      try {
        const counts = this.parseFormula(formula);
        valid.push({ formula, counts, features: this.featurize(counts) });
      } catch (error) {
        if (!(error instanceof FormulaError)) throw error;
        errors.push({ formula, error: error.message });
      }
    }
    const ranked = valid
      .map((v) => ({
        ...v,
        prediction: this.#build(v.formula, v.counts, v.features, false),
      }))
      .sort((a, b) => b.prediction.tc_k - a.prediction.tc_k); // stable, like Python's sorted
    const results = ranked.map((v, i) => ({
      ...(i < explainTop
        ? this.#build(v.formula, v.counts, v.features, true)
        : v.prediction),
      rank: i + 1,
    }));
    return { model_id: this.modelId, ranked: results.length, results, errors };
  }
}

/** Fetch model.json and trees.txt from baseUrl (relative to the page) and build a predictor. */
export async function loadPredictor(baseUrl = './') {
  const base = new URL(baseUrl, globalThis.location?.href);
  const fetchOk = async (name) => {
    const response = await fetch(new URL(name, base));
    if (!response.ok)
      throw new Error(`could not load ${name} (HTTP ${response.status})`);
    return response;
  };
  const manifest = await (await fetchOk('model.json')).json();
  const buffer = await decodeTrees(
    await (await fetchOk(manifest.trees_file)).text(),
    manifest,
  );
  return new TcPredictor(manifest, buffer);
}

/**
 * The tree tables from trees.txt, which holds them gzip-compressed and base64-encoded: a text
 * file, so a static host serves it from the page's own origin (Hugging Face redirects binary
 * files to its CDN, which the page's Content-Security-Policy refuses). gzip's checksum
 * rejects a damaged file.
 */
export async function decodeTrees(text, manifest) {
  if (manifest.trees_encoding !== 'gzip+base64') {
    throw new Error(`unsupported tree encoding ${manifest.trees_encoding}`);
  }
  const binary = atob(text.trim());
  const packed = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) packed[i] = binary.charCodeAt(i);
  const stream = new Blob([packed])
    .stream()
    .pipeThrough(new DecompressionStream('gzip'));
  const buffer = await new Response(stream).arrayBuffer();
  if (buffer.byteLength !== manifest.trees_bytes)
    throw new Error('the tree file is incomplete');
  return buffer;
}

// ---- helpers ------------------------------------------------------------------------

const ARRAY_TYPES = {
  uint32: Uint32Array,
  float32: Float32Array,
  int16: Int16Array,
  uint8: Uint8Array,
};

function loadTrees(spec, buffer) {
  const view = (name) => {
    const { dtype, offset, length } = spec.arrays[name];
    return new ARRAY_TYPES[dtype](buffer, offset, length);
  };
  const base =
    spec.objective === 'binary:logistic'
      ? spec.base_score.map(logit32)
      : spec.base_score;
  return {
    nTrees: spec.n_trees,
    nTargets: spec.n_targets,
    baseScore: base.map(Math.fround),
    treeStart: view('tree_start'),
    treeTarget: view('tree_target'),
    left: view('left'),
    right: view('right'),
    feature: view('feature'),
    condition: view('condition'),
    defaultLeft: view('default_left'),
    cover: spec.arrays.cover ? view('cover') : null,
  };
}

// ---- XGBoost's float32 arithmetic for the classifier -----------------------------------
// XGBoost computes the classifier's base margin and probability in C++ float code that calls
// the C library's logf and expf. On Linux (the API's Docker image, CI) these are glibc's,
// which are not correctly rounded: about 1 result in 2,000 differs from the nearest float.
// So both are ported from glibc (sysdeps/ieee754/flt-32/e_expf.c and e_logf.c), in plain
// double arithmetic, which gives the same bits in every browser. A float operation is the
// double operation rounded to 32 bits (exact for + - * /), hence the Math.fround calls.
const f32 = Math.fround;
const scratch = new DataView(new ArrayBuffer(8));

// ProbToMargin: the base score is stored as a probability; -logf(1.0f / p - 1.0f).
const logit32 = (p) => -logf(f32(f32(1 / f32(p)) - 1));
// Sigmoid: 1.0f / (expf(min(-x, 88.7f)) + 1.0f) (XGBoost's 1e-16 guard cannot change it).
const sigmoid32 = (x) => f32(1 / f32(expf(Math.min(-x, f32(88.7))) + 1));

// 2^(i/32): glibc's __exp2f_data.tab[i] with its index added back.
const EXP2_TABLE = [
  1.0, 1.0218971486541166, 1.0442737824274138, 1.0671404006768237,
  1.0905077326652577, 1.1143867425958924, 1.1387886347566916,
  1.1637248587775775, 1.189207115002721, 1.215247359980469, 1.241857812073484,
  1.2690509571917332, 1.2968395546510096, 1.3252366431597413,
  1.3542555469368927, 1.383909881963832, 1.4142135623730951, 1.4451808069770467,
  1.4768261459394993, 1.5091644275934228, 1.5422108254079407,
  1.5759808451078865, 1.6104903319492543, 1.645755478153965, 1.681792830507429,
  1.718619298122478, 1.7562521603732995, 1.7947090750031072, 1.8340080864093424,
  1.8741676341103, 1.9152065613971474, 1.9571441241754002,
];
const EXPF_INVLN2N = 46.16624130844683; // 32 / ln(2)
const EXPF_SHIFT = 6755399441055744; // 0x1.8p52: adding and subtracting it rounds to an integer
const [EXPF_C0, EXPF_C1, EXPF_C2] = [
  1.6938359250920212e-6, 0.00023459809789509004, 0.021660849396613134,
];

/** glibc's expf for a float32 value x. */
export function expf(x) {
  if (Number.isNaN(x)) return x;
  if (x > 88.72283172607422) return Infinity; // above log(2^128)
  if (x < -103.97207641601562) return 0; // below log(2^-150)
  const z = EXPF_INVLN2N * x; // x * 32 / ln(2) = k + r with |r| <= 1/2
  const kd = z + EXPF_SHIFT - EXPF_SHIFT; // nearest integer k, ties to even
  const r = z - kd;
  const s = EXP2_TABLE[kd & 31] * pow2(kd >> 5); // 2^(k/32), exact
  const p = EXPF_C0 * r + EXPF_C1;
  const r2 = r * r;
  let y = EXPF_C2 * r + 1;
  y = p * r2 + y;
  return f32(y * s);
}

function pow2(n) {
  // 2^n for an integer n in the normal double range
  scratch.setUint32(0, (n + 1023) << 20);
  scratch.setUint32(4, 0);
  return scratch.getFloat64(0);
}

// glibc's __logf_data: 1/c and log(c) for 16 subintervals, and the polynomial.
const LOGF_INVC = [
  1.398907162146528, 1.3403141896637998, 1.286432210124115, 1.2367150214269895,
  1.1906977166711752, 1.1479821020556429, 1.1082251448272158,
  1.0711297413057381, 1.036437278977283, 1.0, 0.9492859795739057,
  0.8951049428609004, 0.8476821620351103, 0.8050314851692001,
  0.7664671008843108, 0.731428603316328,
];
const LOGF_LOGC = [
  -0.33569133332882284, -0.2929040563774074, -0.2518726580937369,
  -0.21245868807117255, -0.17453945183745634, -0.1380057072319758,
  -0.10275976698545139, -0.06871392447020525, -0.0357891387398228, 0.0,
  0.05204517742929496, 0.11081431298787942, 0.1652495223695143,
  0.21687389031699977, 0.2659635028121397, 0.3127556664073557,
];
const LOGF_LN2 = 0.6931471805599453;
const [LOGF_A0, LOGF_A1, LOGF_A2] = [
  -0.25089342214237154, 0.333456765744066, -0.4999997485802103,
];

/** glibc's logf for a float32 value x. */
export function logf(x) {
  scratch.setFloat32(0, x);
  let ix = scratch.getUint32(0);
  if (ix === 0x3f800000) return 0;
  if ((ix - 0x00800000) >>> 0 >= 0x7f000000) {
    // zero, subnormal, negative, inf or nan
    if (x === 0) return -Infinity;
    if (x === Infinity) return x;
    if (!(x > 0)) return NaN;
    scratch.setFloat32(0, x * 8388608); // subnormal: scale by 2^23 (exact)
    ix = scratch.getUint32(0) - (23 << 23);
  }
  // x = 2^k * z with z in [0x3f330000, 2 * 0x3f330000), in subinterval i
  const tmp = (ix - 0x3f330000) >>> 0;
  const i = (tmp >>> 19) & 15;
  const k = (tmp | 0) >> 23;
  scratch.setUint32(0, (ix - ((tmp & 0xff800000) >>> 0)) >>> 0);
  const z = scratch.getFloat32(0);
  const r = z * LOGF_INVC[i] - 1; // log(x) = log1p(z/c - 1) + log(c) + k * ln(2)
  const y0 = LOGF_LOGC[i] + k * LOGF_LN2;
  const r2 = r * r;
  let y = LOGF_A1 * r + LOGF_A2;
  y = LOGF_A0 * r2 + y;
  y = y * r2 + (y0 + r);
  return f32(y);
}

// Walk one tree to its leaf (child indices are relative to the tree's first node).
function leafIndex(trees, start, x) {
  let node = start;
  while (trees.left[node] !== -1) {
    const value = x[trees.feature[node]];
    const goLeft = Number.isNaN(value)
      ? trees.defaultLeft[node] === 1
      : value < trees.condition[node];
    node = start + (goLeft ? trees.left[node] : trees.right[node]);
  }
  return node;
}

// Sum of all trees per output, accumulated in 32-bit floats in tree order, as XGBoost does.
function sumTrees(trees, x) {
  const sums = trees.baseScore.slice();
  for (let t = 0; t < trees.nTrees; t++) {
    const target = trees.treeTarget[t];
    sums[target] = Math.fround(
      sums[target] + trees.condition[leafIndex(trees, trees.treeStart[t], x)],
    );
  }
  return sums;
}

// Python's math.fsum (CPython's msum, finite inputs): the exactly rounded sum.
export function fsum(values) {
  const partials = [];
  for (let x of values) {
    let i = 0;
    for (let j = 0; j < partials.length; j++) {
      let y = partials[j];
      if (Math.abs(x) < Math.abs(y)) [x, y] = [y, x];
      const hi = x + y;
      const lo = y - (hi - x);
      if (lo !== 0) partials[i++] = lo;
      x = hi;
    }
    partials.length = i;
    if (x !== 0) partials.push(x);
  }
  let n = partials.length;
  let hi = 0,
    lo = 0;
  if (n > 0) {
    hi = partials[--n];
    while (n > 0) {
      // sum from the top, stop when the sum becomes inexact
      const x = hi,
        y = partials[--n];
      hi = x + y;
      lo = y - (hi - x);
      if (lo !== 0) break;
    }
    // Make half-even rounding work across multiple partials.
    if (
      n > 0 &&
      ((lo < 0 && partials[n - 1] < 0) || (lo > 0 && partials[n - 1] > 0))
    ) {
      const y = lo * 2,
        x = hi + y;
      if (y === x - hi) hi = x;
    }
  }
  return hi;
}

// fdlibm's natural logarithm, as descriptors.deterministic_log: plain double arithmetic
// (JavaScript never fuses operations), so every browser gets the same bits as Python.
const LN2_HI = 6.9314718036912381649e-1,
  LN2_LO = 1.90821492927058770002e-10;
const TWO54 = 1.8014398509481984e16;
const LG1 = 6.66666666666673513e-1,
  LG2 = 3.999999999940941908e-1,
  LG3 = 2.857142874366239149e-1;
const LG4 = 2.222219843214978396e-1,
  LG5 = 1.818357216161805012e-1,
  LG6 = 1.531383769920937332e-1;
const LG7 = 1.479819860511658591e-1;
const bits = new DataView(new ArrayBuffer(8));

export function deterministicLog(x) {
  if (!(x > 0 && Number.isFinite(x)))
    throw new RangeError(
      `deterministicLog needs a positive finite number, got ${x}`,
    );
  bits.setFloat64(0, x);
  let hx = bits.getInt32(0),
    k = 0;
  if (hx < 0x00100000) {
    // subnormal: scale up
    k -= 54;
    x *= TWO54;
    bits.setFloat64(0, x);
    hx = bits.getInt32(0);
  }
  k += (hx >> 20) - 1023;
  hx &= 0x000fffff;
  let i = (hx + 0x95f64) & 0x100000;
  bits.setInt32(0, hx | (i ^ 0x3ff00000)); // normalise x or x/2 (low word unchanged)
  x = bits.getFloat64(0);
  k += i >> 20;
  const f = x - 1.0;
  if ((0x000fffff & (2 + hx)) < 3) {
    // -2**-20 <= f < 2**-20
    if (f === 0) return k === 0 ? 0 : k * LN2_HI + k * LN2_LO;
    const r = f * f * (0.5 - 0.33333333333333333 * f);
    return k === 0 ? f - r : k * LN2_HI - (r - k * LN2_LO - f);
  }
  const s = f / (2.0 + f);
  const z = s * s;
  i = hx - 0x6147a;
  const w = z * z;
  const j = 0x6b851 - hx;
  const t1 = w * (LG2 + w * (LG4 + w * LG6));
  const t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
  i |= j;
  const r = t2 + t1;
  if (i > 0) {
    const hfsq = 0.5 * f * f;
    return k === 0
      ? f - (hfsq - s * (hfsq + r))
      : k * LN2_HI - (hfsq - (s * (hfsq + r) + k * LN2_LO) - f);
  }
  return k === 0
    ? f - s * (f - r)
    : k * LN2_HI - (s * (f - r) - k * LN2_LO - f);
}

// Python's round(x, digits) and f"{x:.{digits}f}" round halves to even on the exact binary
// value; toFixed rounds them up. Exact binary halves (like 0.125) are corrected here.
function pyFixed(x, digits) {
  const text = x.toFixed(digits);
  const scaled = x * 10 ** digits;
  if (Math.abs(scaled) % 1 === 0.5 && Number.isFinite(scaled)) {
    const even =
      Math.trunc(scaled) % 2 === 0
        ? Math.trunc(scaled)
        : Math.trunc(scaled) + Math.sign(scaled);
    return (even / 10 ** digits).toFixed(digits);
  }
  return text;
}
const round = (x, digits) => Number(pyFixed(x, digits));

function maxDepth(trees) {
  let deepest = 0;
  const visit = (start, node, depth) => {
    deepest = Math.max(deepest, depth);
    if (trees.left[node] === -1) return;
    visit(start, start + trees.left[node], depth + 1);
    visit(start, start + trees.right[node], depth + 1);
  };
  for (let t = 0; t < trees.nTrees; t++)
    visit(trees.treeStart[t], trees.treeStart[t], 0);
  return deepest;
}

// Expected value of each tree (leaf values weighted by training cover), XGBoost's baseline.
function treeMeans(trees) {
  const means = new Float64Array(trees.nTrees);
  const mean = (start, node) => {
    if (trees.left[node] === -1) return trees.condition[node];
    const l = start + trees.left[node],
      r = start + trees.right[node];
    return (
      (mean(start, l) * trees.cover[l] + mean(start, r) * trees.cover[r]) /
      trees.cover[node]
    );
  };
  for (let t = 0; t < trees.nTrees; t++)
    means[t] = mean(trees.treeStart[t], trees.treeStart[t]);
  return means;
}

// ---- TreeSHAP (Lundberg et al., 2018), as implemented in XGBoost's RegTree::TreeShap ----
function newPath(size) {
  return {
    feature: new Int32Array(size),
    zero: new Float64Array(size),
    one: new Float64Array(size),
    weight: new Float64Array(size),
  };
}

function extendPath(p, at, depth, zero, one, feature) {
  p.feature[at + depth] = feature;
  p.zero[at + depth] = zero;
  p.one[at + depth] = one;
  p.weight[at + depth] = depth === 0 ? 1 : 0;
  for (let i = depth - 1; i >= 0; i--) {
    p.weight[at + i + 1] += (one * p.weight[at + i] * (i + 1)) / (depth + 1);
    p.weight[at + i] = (zero * p.weight[at + i] * (depth - i)) / (depth + 1);
  }
}

function unwindPath(p, at, depth, index) {
  const one = p.one[at + index],
    zero = p.zero[at + index];
  let nextOne = p.weight[at + depth];
  for (let i = depth - 1; i >= 0; i--) {
    if (one !== 0) {
      const tmp = p.weight[at + i];
      p.weight[at + i] = (nextOne * (depth + 1)) / ((i + 1) * one);
      nextOne = tmp - (p.weight[at + i] * zero * (depth - i)) / (depth + 1);
    } else {
      p.weight[at + i] =
        (p.weight[at + i] * (depth + 1)) / (zero * (depth - i));
    }
  }
  for (let i = index; i < depth; i++) {
    p.feature[at + i] = p.feature[at + i + 1];
    p.zero[at + i] = p.zero[at + i + 1];
    p.one[at + i] = p.one[at + i + 1];
  }
}

function unwoundPathSum(p, at, depth, index) {
  const one = p.one[at + index],
    zero = p.zero[at + index];
  let nextOne = p.weight[at + depth],
    total = 0;
  for (let i = depth - 1; i >= 0; i--) {
    if (one !== 0) {
      const tmp = (nextOne * (depth + 1)) / ((i + 1) * one);
      total += tmp;
      nextOne = p.weight[at + i] - tmp * zero * ((depth - i) / (depth + 1));
    } else if (zero !== 0) {
      total += p.weight[at + i] / zero / ((depth - i) / (depth + 1));
    }
  }
  return total;
}

function treeShap(trees, start, x, phi, path) {
  const recurse = (node, parentAt, depth, zero, one, feature) => {
    const at = parentAt + depth + 1; // this call's copy of the path, after the parent's
    for (let i = 0; parentAt >= 0 && i <= depth; i++) {
      path.feature[at + i] = path.feature[parentAt + i];
      path.zero[at + i] = path.zero[parentAt + i];
      path.one[at + i] = path.one[parentAt + i];
      path.weight[at + i] = path.weight[parentAt + i];
    }
    extendPath(path, at, depth, zero, one, feature);
    if (trees.left[node] === -1) {
      const leaf = trees.condition[node];
      for (let i = 1; i <= depth; i++) {
        const w = unwoundPathSum(path, at, depth, i);
        phi[path.feature[at + i]] +=
          w * (path.one[at + i] - path.zero[at + i]) * leaf;
      }
      return;
    }
    const split = trees.feature[node];
    const value = x[split];
    const goLeft = Number.isNaN(value)
      ? trees.defaultLeft[node] === 1
      : value < trees.condition[node];
    const left = start + trees.left[node],
      right = start + trees.right[node];
    const hot = goLeft ? left : right,
      cold = goLeft ? right : left;
    const cover = trees.cover[node];
    let incomingZero = 1,
      incomingOne = 1;
    let index = 0;
    while (index <= depth && path.feature[at + index] !== split) index++;
    if (index !== depth + 1) {
      // already split on this feature: undo it so it can be redone
      incomingZero = path.zero[at + index];
      incomingOne = path.one[at + index];
      unwindPath(path, at, depth, index);
      depth -= 1;
    }
    recurse(
      hot,
      at,
      depth + 1,
      (trees.cover[hot] / cover) * incomingZero,
      incomingOne,
      split,
    );
    recurse(
      cold,
      at,
      depth + 1,
      (trees.cover[cold] / cover) * incomingZero,
      0,
      split,
    );
  };
  recurse(start, -1, 0, 1, 1, -1);
}
