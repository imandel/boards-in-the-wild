import { RelockEngine } from "./relock.js";

let engine = null;
let renderBitmap = null;

function reply(id, message, transfer = []) {
  self.postMessage({ id, ...message }, transfer);
}

self.onmessage = async (event) => {
  const { id, type } = event.data;
  try {
    if (type === "init") {
      engine = new RelockEngine(event.data.manifest);
      const ep = await engine.init();
      reply(id, { kind: "result", value: ep });
      return;
    }

    if (!engine) throw new Error("registration worker is not initialized");

    if (type === "set-render") {
      renderBitmap?.close?.();
      renderBitmap = event.data.bitmap;
      engine.setRenderImage(renderBitmap);
      reply(id, { kind: "result", value: true });
      return;
    }

    if (type === "lock-frame") {
      const frameBitmap = event.data.bitmap;
      try {
        const result = await engine.lockFrame(
          frameBitmap,
          (message) => reply(id, { kind: "status", message }),
          event.data.options,
        );
        reply(id, { kind: "result", value: result });
      } finally {
        frameBitmap?.close?.();
      }
      return;
    }

    throw new Error(`unknown registration worker message: ${type}`);
  } catch (error) {
    reply(id, {
      kind: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
