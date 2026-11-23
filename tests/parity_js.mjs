// Runs the dashboard's own calculation (compare.js `options`, app.js `evaluateScenario`) outside the browser,
// for tests/test_agent_parity.py. Usage: node parity_js.mjs <dist dir> <cases.json>
import { readFileSync } from "node:fs";
import vm from "node:vm";

const [dist, casesPath] = process.argv.slice(2);
const read = name => readFileSync(`${dist}/${name}`, "utf8");
const between = (source, from, to) => {
  const start = source.indexOf(from);
  const end = source.indexOf(to);
  if (start < 0 || end <= start) throw new Error(`Could not find ${from} .. ${to}`);
  return source.slice(start, end);
};

const model = JSON.parse(read("model-data.js").trim().replace(/^window\.MODEL_DATA = /, "").replace(/;$/, ""));
const context = vm.createContext({ model, inputs: {} });
vm.runInContext(
  'const byId = id => ({ value: String(inputs[id] ?? "") });\n'
  + between(read("compare.js"), "function numberInput", "function renderBaseline")
  + between(read("app.js"), "function evaluateScenario", "function renderScenario"),
  context);

const items = new Map(model.items.map(item => [item.id, item]));
const cases = JSON.parse(readFileSync(casesPath, "utf8"));
const store = cases.store.map(({ id, cost, share }) => {
  const item = items.get(id);
  const price = context.unitPrice(item);
  // What the form holds: the cost the dashboard prefills on item selection, and an empty share (each benefit's
  // own default), unless the case overrides them.
  context.inputs = {
    "unit-cost": cost ?? item.cost ?? (price ? Math.round(price * .7) : ""),
    "supplier-share": share ?? "",
  };
  return { id, rows: context.options(item) };
});
const homeshop = cases.homeshop.map(input => context.evaluateScenario(input));
process.stdout.write(JSON.stringify({ store, homeshop }));
