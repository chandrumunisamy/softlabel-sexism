const $ = (selector) => document.querySelector(selector);
const defaults = {
  explicit: {text: "Women are too emotional to be leaders.", label: "Sexist", probability: 0.91},
  miss: {text: "She only got the job because she is pretty.", label: "Not sexist", probability: 0.0689, knownMiss: true}
};
const metrics = {
  kl: {values: [.297,.239,.230], max: .35, note: "Lower is better. KL measures distance from the observed vote shares."},
  f1: {values: [.808,.814,.813], max: 1, note: "Higher is better. Macro-F1 gives both classes equal weight."}
};
const input = $("#post"), error = $("#error"), form = $("#classify"), submit = $("button[type=submit]");
const samples = [...document.querySelectorAll("[data-case]")];
const display = $(".output");
let revision = 0, worker, busy = false, timer;

function showResult(result, saved) {
  const score = result.probability * 100;
  $("#origin").textContent = saved ? "SAVED CHECKPOINT EXAMPLE" : "BROWSER INFERENCE";
  $("#prediction").textContent = result.label;
  $("#detail").textContent = saved ? "Mixed-label MiniLM" : "Mixed-label MiniLM · INT8";
  $("#score").textContent = `${score.toFixed(2)}%`;
  $("#meter").setAttribute("aria-valuenow", score.toFixed(2));
  $("#meter").style.setProperty("--score", `${score}%`);
  $("#votes").textContent = `${(result.probability * 3).toFixed(2)} expected sexist votes out of 3`;
  $("#note").textContent = result.knownMiss
    ? "This example exposes a failure on implicit sexism. A low vote estimate can still be a mistake."
    : "The vote estimate is a model output. The label uses the raw score and a threshold of 0.57.";
}

function markStale() {
  revision++;
  error.hidden = true;
  $("#origin").textContent = "PREVIOUS RESULT";
}
function reset() {
  busy = false;
  clearTimeout(timer);
  submit.disabled = false;
  submit.textContent = "Classify text";
  display.removeAttribute("aria-busy");
}
function fail(message) {
  reset();
  worker?.terminate();
  worker = undefined;
  error.textContent = message;
  error.hidden = false;
}

samples.forEach((button) => button.addEventListener("click", () => {
  markStale();
  const sample = defaults[button.dataset.case];
  input.value = sample.text;
  input.setCustomValidity("");
  samples.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
  showResult(sample, true);
}));
input.addEventListener("input", () => {
  input.setCustomValidity("");
  markStale();
  samples.forEach((item) => item.setAttribute("aria-pressed", "false"));
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (busy) return;
  const text = input.value.trim();
  if (!text) {
    input.setCustomValidity("Enter some text to classify.");
    input.reportValidity();
    return;
  }
  busy = true;
  error.hidden = true;
  submit.disabled = true;
  submit.textContent = worker ? "Classifying…" : "Loading model…";
  display.setAttribute("aria-busy", "true");
  const current = revision;
  try {
    if (!worker) worker = new Worker("./model.js", {type: "module"});
    worker.onerror = () => fail("The browser model could not load. Try again, or use a saved example.");
    worker.onmessage = ({data}) => {
      if (data.error) { fail(data.error); return; }
      if (data.loading) { submit.textContent = "Classifying…"; return; }
      reset();
      if (current === revision) showResult(data, false);
    };
    timer = setTimeout(() => fail("The model timed out. Try again when the connection is stable."), 90000);
    worker.postMessage(text);
  } catch {
    fail("The browser model could not start. Try again, or use a saved example.");
  }
});
function renderChart(key) {
  const {values, max, note} = metrics[key];
  $("#chart").replaceChildren(...["Hard labels", "Mixed labels", "Soft labels"].map((name, i) => {
    const row = document.createElement("div");
    row.className = "bar";
    const title = document.createElement("span"), track = document.createElement("div"), fill = document.createElement("span");
    const value = document.createElement("strong");
    title.textContent = name;
    track.className = "track";
    track.setAttribute("aria-hidden", "true");
    fill.style.width = `${values[i] / max * 100}%`;
    value.textContent = values[i].toFixed(3);
    track.append(fill);
    row.append(title, track, value);
    return row;
  }));
  $("#direction").textContent = note;
  document.querySelectorAll("[data-metric]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.metric === key)));
}
document.querySelectorAll("[data-metric]").forEach((button) => button.addEventListener("click", () => renderChart(button.dataset.metric)));
renderChart("kl");
