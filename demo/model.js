import {Tokenizer} from "./vendor/tokenizers.mjs";
import * as ort from "./vendor/ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
let load;

async function json(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`Unable to load ${name}`);
  return response.json();
}

async function initialize() {
  const [definition, config, calibration, session] = await Promise.all([
    json("tokenizer.json"), json("tokenizer_config.json"), json("calibration.json"),
    ort.InferenceSession.create(new URL("minilm-int8.onnx", import.meta.url).href, {executionProviders: ["wasm"]})
  ]);
  return {tokenizer: new Tokenizer(definition, config), calibration, session};
}

self.onmessage = async ({data: text}) => {
  try {
    load ??= initialize();
    const {tokenizer, calibration, session} = await load;
    self.postMessage({loading: true});
    const {ids} = tokenizer.encode(text);
    const tokens = ids.length > 128 ? [...ids.slice(0, 127), ids.at(-1)] : ids;
    const size = [1, tokens.length];
    const result = await session.run({
      input_ids: new ort.Tensor("int64", BigInt64Array.from(tokens, BigInt), size),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(tokens.length).fill(1n), size)
    });
    const logit = result.logits.data[0];
    const sigmoid = (x) => 1 / (1 + Math.exp(-x));
    self.postMessage({label: sigmoid(logit) >= calibration.threshold ? "Sexist" : "Not sexist",
      probability: sigmoid(logit / calibration.temperature)});
  } catch (error) {
    console.error(error);
    self.postMessage({error: "Inference could not finish. Try again, or use a saved example."});
  }
};
