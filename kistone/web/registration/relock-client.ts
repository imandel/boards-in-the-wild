type PendingCall = {
  resolve: (value: any) => void;
  reject: (error: Error) => void;
  onStatus?: (message: string) => void;
  cleanup: () => void;
};

function abortError(): DOMException {
  return new DOMException("Registration cancelled", "AbortError");
}

function throwIfAborted(signal?: AbortSignal) {
  if (signal?.aborted) throw abortError();
}

export class RelockWorkerClient {
  private worker: Worker;
  private pending = new Map<number, PendingCall>();
  private nextId = 1;

  constructor(private manifest: Record<string, unknown>) {
    const workerUrl = new URL("./registration/relock-worker.js?v=20260716-worker-icons", document.baseURI);
    this.worker = new Worker(workerUrl, { type: "module", name: "kistone-registration" });
    this.worker.onmessage = (event) => this.onMessage(event.data);
    this.worker.onerror = (event) => {
      this.failAll(new Error(event.message || "Registration worker failed"));
    };
  }

  private onMessage(data: any) {
    // relock.js emits optional diagnostic events directly from the worker.
    if (data?.id === -1) return;
    const call = this.pending.get(data?.id);
    if (!call) return;
    if (data.kind === "status") {
      call.onStatus?.(data.message);
      return;
    }
    this.pending.delete(data.id);
    call.cleanup();
    if (data.kind === "error") call.reject(new Error(data.message || "Registration failed"));
    else call.resolve(data.value);
  }

  private failAll(error: Error) {
    for (const [, call] of this.pending) {
      call.cleanup();
      call.reject(error);
    }
    this.pending.clear();
  }

  private call(
    type: string,
    payload: Record<string, unknown>,
    transfer: Transferable[] = [],
    onStatus?: (message: string) => void,
    signal?: AbortSignal,
  ): Promise<any> {
    throwIfAborted(signal);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const onAbort = () => {
        this.dispose(abortError());
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      const pending: PendingCall = {
        resolve,
        reject,
        onStatus,
        cleanup: () => signal?.removeEventListener("abort", onAbort),
      };
      this.pending.set(id, pending);
      try {
        this.worker.postMessage({ id, type, ...payload }, transfer);
      } catch (error) {
        this.pending.delete(id);
        pending.cleanup();
        reject(error instanceof Error ? error : new Error(String(error)));
      }
    });
  }

  async init(signal?: AbortSignal): Promise<string> {
    return await this.call("init", { manifest: this.manifest }, [], undefined, signal);
  }

  async setRenderImage(source: CanvasImageSource, signal?: AbortSignal) {
    throwIfAborted(signal);
    const bitmap = await createImageBitmap(source);
    if (signal?.aborted) {
      bitmap.close();
      throw abortError();
    }
    await this.call("set-render", { bitmap }, [bitmap], undefined, signal);
  }

  async lockFrame(
    source: CanvasImageSource,
    onStatus: ((message: string) => void) | undefined,
    options: Record<string, unknown>,
    signal?: AbortSignal,
  ) {
    throwIfAborted(signal);
    const bitmap = await createImageBitmap(source);
    if (signal?.aborted) {
      bitmap.close();
      throw abortError();
    }
    return await this.call("lock-frame", { bitmap, options }, [bitmap], onStatus, signal);
  }

  dispose(reason: Error = abortError()) {
    this.worker.terminate();
    this.failAll(reason);
  }
}
