// Runs the demo chat engine of dist/chat.js (the part between its two markers) outside the browser,
// for tests/test_agent_chat.py. Usage: node chat_engine.mjs <dist dir> <cases.json>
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
  + between(read("chat.js"), "// --- demo engine", "// --- end of demo engine")
  + "\nthis.chatParse = chatParse; this.chatJudge = chatJudge; this.chatFind = chatFind; this.chatRounds = chatRounds;",
  context);

const items = new Map(model.items.map(item => [item.id, item]));
const cases = JSON.parse(readFileSync(casesPath, "utf8"));
const judged = cases.judge.map(({ id, stock, budget }) => {
  const item = items.get(id);
  const price = context.unitPrice(item);
  context.inputs = { "unit-cost": item.cost ?? (price ? Math.round(price * .7) : ""), "supplier-share": "" };
  const rows = context.options(item);
  const defaults = context.numberInput("unit-cost") === item.cost;
  const verdict = context.chatJudge(item, rows, { stock, budget }, defaults);
  const by = Object.fromEntries(rows.map(row => [row.arm, row]));
  return { ...verdict, rounds: verdict.second ? context.chatRounds(by[verdict.best].lift, by[verdict.second].lift) : null };
});
const parsed = cases.parse.map(([text, mode]) => context.chatParse(text, mode));
const found = cases.find.map(([query, text]) => context.chatFind(model.items, query, text ?? "").map(item => item.id));
process.stdout.write(JSON.stringify({ judged, parsed, found }));
