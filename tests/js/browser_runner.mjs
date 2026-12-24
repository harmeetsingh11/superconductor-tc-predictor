// Runs the in-browser predictor (web/browser.js) under Node.js for tests/test_browser.py.
//
//   node tests/js/browser_runner.mjs <site directory> <request.json>
//
// The request lists what to compute; the answers are printed as JSON on stdout.
import { copyFileSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [siteDir, requestFile] = process.argv.slice(2);

// browser.js is an ES module. Browsers know that from <script type="module"> and import(),
// but Node reads a .js file outside a "type": "module" package as CommonJS (Node 20 and
// older fail; newer versions guess from the syntax). A .mjs copy is an ES module everywhere.
const copyDir = mkdtempSync(join(tmpdir(), 'browser-js-'));
const modulePath = join(copyDir, 'browser.mjs');
copyFileSync(join(siteDir, 'browser.js'), modulePath);
const { TcPredictor, FormulaError, fsum, deterministicLog, expf, logf } =
  await import(pathToFileURL(modulePath).href);
rmSync(copyDir, { recursive: true, force: true });
const manifest = JSON.parse(readFileSync(join(siteDir, 'model.json'), 'utf8'));
const bytes = readFileSync(join(siteDir, manifest.trees_file));
const predictor = new TcPredictor(
  manifest,
  bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
);
const request = JSON.parse(readFileSync(requestFile, 'utf8'));

const attempt = (fn) => {
  try {
    return { ok: fn() };
  } catch (error) {
    if (!(error instanceof FormulaError)) throw error;
    return { error: error.message };
  }
};

const answer = {};
if (request.logs) answer.logs = request.logs.map(deterministicLog);
if (request.fsums) answer.fsums = request.fsums.map(fsum);
if (request.expf) answer.expf = request.expf.map(expf);
if (request.logf) answer.logf = request.logf.map(logf);
if (request.features) {
  answer.features = request.features.map((f) =>
    Array.from(predictor.featurize(predictor.parseFormula(f))),
  );
}
if (request.unexplained) {
  // predictions without explanations, through screen() in chunks
  answer.unexplained = {};
  for (let i = 0; i < request.unexplained.length; i += 1000) {
    const result = predictor.screen(request.unexplained.slice(i, i + 1000), 0);
    for (const r of result.results) {
      const { rank, ...prediction } = r;
      answer.unexplained[r.formula] = prediction;
    }
  }
}
if (request.raw) {
  // the three models' raw float32 outputs, before any rounding
  answer.raw = request.raw.map((f) => {
    const { tc, quantiles, margin, probability } = predictor.rawOutputs(
      predictor.featurize(predictor.parseFormula(f)),
    );
    return [tc, ...quantiles, margin, probability];
  });
}
if (request.predict)
  answer.predict = request.predict.map((f) =>
    attempt(() => predictor.predict(f)),
  );
if (request.contributions) {
  answer.contributions = request.contributions.map((f) =>
    Array.from(
      predictor.contributions(predictor.featurize(predictor.parseFormula(f))),
    ),
  );
}
if (request.screen)
  answer.screen = attempt(() =>
    predictor.screen(request.screen.formulas, request.screen.explain_top),
  );
process.stdout.write(JSON.stringify(answer));
