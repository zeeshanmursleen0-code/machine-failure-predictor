// Fills the dashboard from results.js and runs the trained network from model.js.
const results = window.RESULTS;
const model = window.MODEL;

function table(id, head, rows) {
  const cells = (row, tag) => row.map((v) => `<${tag}>${v}</${tag}>`).join("");
  document.getElementById(id).innerHTML =
    `<tr>${cells(head, "th")}</tr>` + rows.map((r) => `<tr>${cells(r, "td")}</tr>`).join("");
}
const pct = (v) => (100 * v).toFixed(1) + "%";
const short = (v) => (Number.isInteger(v) ? v : Number(v.toPrecision(3)));

function drawLoss(history) {
  const all = history.train_loss.concat(history.val_loss);
  const max = Math.max(...all);
  const n = history.train_loss.length;
  const x = (i) => 35 + (i * 355) / Math.max(n - 1, 1);
  const y = (v) => 190 - (v / max) * 175;
  const line = (values, color) =>
    `<polyline fill="none" stroke="${color}" stroke-width="2" points="${values
      .map((v, i) => `${x(i)},${y(v)}`).join(" ")}"/>`;
  const best = x(history.best_epoch - 1);
  document.getElementById("loss").innerHTML =
    line(history.train_loss, "#38bdf8") + line(history.val_loss, "#fb923c") +
    `<line x1="${best}" x2="${best}" y1="10" y2="190" stroke="#94a3b8" stroke-dasharray="4"/>` +
    `<text x="0" y="18">${max.toFixed(2)}</text><text x="20" y="194">0</text>` +
    `<text x="35" y="210">epoch 1</text><text x="345" y="210">epoch ${n}</text>`;
  document.getElementById("loss-note").textContent =
    `Blue: training. Orange: validation. Dashed line: best epoch (${history.best_epoch}).`;
}

function render() {
  table("splits", ["Set", "Records", "Failures"],
    Object.entries(results.splits).map(([k, v]) => [k, v.rows, v.failures]));
  const p = results.best_params;
  document.getElementById("shapes").textContent =
    `10 inputs → ${p.hidden1} → ${p.hidden2} → 1 output`;
  table("params", ["Hyperparameter", "Range searched", "Best value"],
    Object.entries(p).map(([k, v]) => [k, results.ranges[k], short(v)]));
  const names = { recall: "Recall", precision: "Precision", f1: "F1", pr_auc: "PR-AUC" };
  table("scores", ["Metric", "Neural network", "Random forest"],
    Object.entries(names).map(([k, n]) => [n, pct(results.test[k]), pct(results.forest[k])]));
  const c = results.confusion;
  table("confusion", ["", "Predicted OK", "Predicted failure"],
    [["Actual OK", c[0][0], c[0][1]], ["Actual failure", c[1][0], c[1][1]]]);
  drawLoss(results.history);
  table("runs", ["Trial", "Val PR-AUC", "lr", "hidden1", "hidden2", "dropout", "batch", "weight decay"],
    results.runs.slice(0, 10).map((r) => [r.trial, pct(r.val_pr_auc), short(r.lr), r.hidden1,
      r.hidden2, short(r.dropout), r.batch_size, short(r.weight_decay)]));
}

// The same steps as the Python code: features, scaling, then three linear layers.
function score(input) {
  const power = (input.torque * input.speed * 2 * Math.PI) / 60;
  const numeric = [input.air, input.process, input.speed, input.torque, input.wear,
    input.process - input.air, power];
  let x = numeric.map((v, i) => (v - model.scaler.mean[i]) / model.scaler.std[i]);
  x = x.concat(["L", "M", "H"].map((t) => (input.type === t ? 1 : 0)));
  for (const layer of [0, 3, 6]) {
    const w = model.weights[`layers.${layer}.weight`];
    const b = model.weights[`layers.${layer}.bias`];
    x = w.map((row, j) => row.reduce((sum, v, i) => sum + v * x[i], b[j]));
    if (layer !== 6) x = x.map((v) => Math.max(v, 0));
  }
  return 1 / (1 + Math.exp(-x[0]));
}

const output = document.getElementById("prediction");
if (results && model) {
  render();
} else {
  output.textContent = "No results yet. Run: python -m src.tune";
}

document.getElementById("predict-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!model) return;
  const data = new FormData(event.target);
  const input = { type: data.get("type") };
  for (const key of ["air", "process", "speed", "torque", "wear"]) input[key] = Number(data.get(key));
  const value = score(input);
  const alert = value >= model.threshold;
  output.style.color = alert ? "var(--warn)" : "var(--accent)";
  output.textContent = `Risk score ${value.toFixed(3)} (alert at ${model.threshold.toFixed(2)}): ` +
    (alert ? "inspect this machine." : "no alert.");
});
