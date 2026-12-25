// Exercise the file-only demo without starting a server.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  constructor() { this.children = []; this.style = {}; this.value = ""; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  focus() {}
}
const nodes = Object.fromEntries(["ticket", "result", "examples", "run"].map(id => [id, new Element()]));
nodes.ticket.value = "My credit card payment was declined";
const document = {
  getElementById: id => nodes[id],
  createElement: () => new Element()
};
const html = fs.readFileSync(path.join(__dirname, "demo.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const context = vm.createContext({ document });
vm.runInContext(script, context);
assert.equal(nodes.examples.children.length, 4);
assert.equal(nodes.result.children[0].children[0].textContent, "Billing");
for (const [message, expected] of [
  ["My parcel is late", "delivery"],
  ["I want to exchange these shoes", "returns"],
  ["The app freezes on startup", "technical"]
]) {
  assert.equal(context.localPredict(message).label, expected);
}
nodes.ticket.value = "xyzzy qwerty";
nodes.run.onclick();
assert.equal(nodes.result.children[0].textContent, "Manual review");
const { execFileSync } = require("node:child_process");
const cases = [
  "My payment failed in the app",
  "The app crashes when I pay",
  "I was charged for an order that never arrived",
  "My parcel is late",
  "xyzzy qwerty"
];
const reference = JSON.parse(execFileSync("python", ["-c",
  "import json,sys; from model import load_model,predict; m=load_model(); print(json.dumps([predict(m,s) for s in json.load(sys.stdin)]))"
], { cwd: __dirname, input: JSON.stringify(cases), encoding: "utf8" }));
for (let i = 0; i < cases.length; i++) {
  const actual = context.localPredict(cases[i]);
  assert.equal(actual.label, reference[i].label);
  assert.equal(actual.decision, reference[i].decision);
  assert.equal(actual.review_reason, reference[i].review_reason);
  for (const [label, score] of Object.entries(reference[i].probabilities)) {
    assert.ok(Math.abs(actual.probabilities[label] - score) < 1e-9);
  }
}
console.log("Standalone demo checks passed.");
