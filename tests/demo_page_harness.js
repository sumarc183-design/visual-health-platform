// Exécute le script de src/pipeline/demo_page.html sous Node, avec un DOM et un fetch simulés
// dont les réponses arrivent quand le scénario le décide (tests/test_demo_page_js.py).
// Usage : node demo_page_harness.js <page.html> <scénario> ; écrit le résultat en JSON.
"use strict";
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

const els = {};
const el = (id) => (els[id] ??= { id, innerHTML: "", textContent: "", value: "", hidden: true, disabled: false, checked: false, files: [] });
const form = el("f");
form.data = { usage: "dr_screening", carte: [] };
const pending = [];
const revoked = [];
let blobs = 0;
const context = {
  document: { getElementById: el },
  FormData: class {
    constructor(f) { this.d = f.data; }
    get(k) { return this.d[k]; }
    getAll(k) { return [].concat(this.d[k] ?? []); }
  },
  fetch: (url, opts) => new Promise((resolve) => pending.push({ url, opts, resolve })),
  URL: { createObjectURL: () => `blob:${++blobs}`, revokeObjectURL: (u) => revoked.push(u) },
  JSON, Object, String, Error, encodeURIComponent,
};
vm.createContext(context);
vm.runInContext(script, context);
const state = (expr) => vm.runInContext(expr, context);

const tick = async () => { for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r)); };
const reply = async (body, ok = true) => {
  pending.shift().resolve({ ok, status: ok ? 200 : 400, json: async () => body });
  await tick();
};
const analysis = (extra = {}) => ({
  summary: "s", disclaimer: "d", quality: { usable: true }, status: "analysée",
  findings: { DR: { probability: 0.7, threshold: 0.5, decision: "positif" } },
  modality: { agrees: true }, ...extra,
});
const decision = (eyes) => ({ eyes, score: 0.7, threshold: 0.5, refer: true, disclaimer: "d", warnings: [] });
const submit = async (eye) => {
  el("file").files = [{ name: "img.png" }];
  el("eye").value = eye;
  form.onsubmit({ preventDefault() {} });
  await tick();
};
const click = async (id) => { el(id).onclick(); await tick(); };
const eyes = () => JSON.parse(state("JSON.stringify(eyes)"));

const scenarios = {
  async duplicated_content(){
    for(const eye of ["G","D"]){await submit(eye);await reply(analysis({image_sha256:"aaa"}));}
    return {eyes:eyes().length,out:el("out").innerHTML};
  },
  async cancelled_analysis(){
    await submit("G");const sent=pending[0].url;await click("cancel");
    const stop=pending[pending.length-1];await reply(analysis());
    return {eyes:eyes().length,out:el("out").innerHTML,sent,stop:stop.url,method:stop.opts.method};
  },
  async eye_changed_during_analysis() {
    await submit("G");
    el("eye").value = "D";
    await reply(analysis());
    return { eyes: eyes().map((e) => e.eye) };
  },
  async eye_is_reset_after_each_image() {
    await submit("G");
    await reply(analysis());
    return { eye: el("eye").value };
  },
  async new_patient_during_analysis() {
    await submit("G");
    await click("ptnew");
    await reply(analysis());
    return { eyes: eyes().length, out: el("out").innerHTML };
  },
  async new_patient_resets_the_page() {
    await submit("G");
    await reply(analysis());
    el("file").value = "C:\\fakepath\\img.png";
    await click("ptnew");
    return { out: el("out").innerHTML, file: el("file").value, revoked, hidden: el("pt").hidden };
  },
  async image_added_after_a_decision() {
    await submit("G");
    await reply(analysis());
    await click("ptgo");
    await reply(decision({ G: { score: 0.7, images: 1, flagged: false } }));
    const before = el("ptout").innerHTML;
    await submit("D");
    await reply(analysis());
    return { before, after: el("ptout").innerHTML };
  },
  async image_added_while_deciding() {
    await submit("G");
    await reply(analysis());
    await click("ptgo");
    await submit("D");
    pending.reverse(); // l'analyse de la seconde image répond avant la décision
    await reply(analysis());
    await reply(decision({ G: { score: 0.7, images: 1, flagged: false } }));
    return { eyes: eyes().length, ptout: el("ptout").innerHTML };
  },
  async single_eye_title() {
    await submit("G");
    await reply(analysis());
    await click("ptgo");
    await reply(decision({ G: { score: 0.7, images: 1, flagged: false } }));
    return { ptout: el("ptout").innerHTML };
  },
  async remove_last_image() {
    await submit("G");
    await reply(analysis());
    await submit("D");
    await reply(analysis());
    await click("ptundo");
    return { eyes: eyes().map((e) => e.eye), list: el("ptlist").textContent };
  },
  async preview_url_is_released() {
    await submit("");
    await reply(analysis());
    await submit("");
    await reply(analysis());
    return { revoked };
  },
  async router_disagrees_with_a_negative() {
    await submit("");
    await reply(analysis({
      modality: { agrees: false },
      findings: { DR: { probability: 0.1, threshold: 0.5, decision: "négatif" } },
    }));
    return { out: el("out").innerHTML };
  },
};

scenarios[process.argv[3]]().then((result) => process.stdout.write(JSON.stringify(result)));
