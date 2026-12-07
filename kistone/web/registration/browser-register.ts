import type { KicadPCB } from "../../vendor/kicanvas/src/kicad/board";
import { RelockWorkerClient } from "./relock-client";
import { generateRegistrationMasks, type RegistrationMask } from "./mask-generator";

type BoardSide = "F" | "B";
type Rect = { x: number; y: number; w: number; h: number };

export type BrowserRegistrationView = {
  id?: string;
  label?: string;
  side: BoardSide;
  photo: string;
  H: number[];
  render_bbox: Rect;
  match?: Record<string, unknown>;
};

const COARSE_SCALES = [0.30, 0.40, 0.50, 0.60];
const FULL_SCALES = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.0];

function abortError(): DOMException {
  return new DOMException("Registration cancelled", "AbortError");
}

function throwIfAborted(signal?: AbortSignal) {
  if (signal?.aborted) throw abortError();
}

function loadImage(url: string, signal?: AbortSignal): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    throwIfAborted(signal);
    const image = new Image();
    image.decoding = "async";
    const cleanup = () => signal?.removeEventListener("abort", onAbort);
    const onAbort = () => {
      image.src = "";
      cleanup();
      reject(abortError());
    };
    image.onload = () => {
      cleanup();
      resolve(image);
    };
    image.onerror = () => {
      cleanup();
      reject(new Error(`could not load photo ${url}`));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    image.src = url;
  });
}

// Smallest corner angle allowed for the board box once projected into the
// photo. Only 0.63% of the 9,449 validated Boards in the Wild registrations
// have a sharper corner; XFeat matches that skewed are almost always wrong.
const MIN_PROJECTED_CORNER_DEG = 55;

function projectPoint(H: ArrayLike<number>, x: number, y: number): [number, number] | null {
  const w = H[6] * x + H[7] * y + H[8];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-12) return null;
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}

/** True when the board box projects to a convex quad with no extreme corners. */
function plausibleBoardQuad(H: ArrayLike<number>, box: Rect): boolean {
  const corners: Array<[number, number]> = [
    [box.x, box.y], [box.x + box.w, box.y], [box.x + box.w, box.y + box.h], [box.x, box.y + box.h],
  ];
  const w = corners.map(([x, y]) => H[6] * x + H[7] * y + H[8]);
  if (!(w.every((v) => v > 0) || w.every((v) => v < 0))) return false; // board crosses the horizon
  const quad = corners.map(([x, y]) => projectPoint(H, x, y));
  if (quad.some((p) => !p || !Number.isFinite(p[0]) || !Number.isFinite(p[1]))) return false;
  const q = quad as Array<[number, number]>;
  let turn = 0;
  for (let k = 0; k < 4; k++) {
    const [px, py] = q[(k + 3) % 4], [cx, cy] = q[k], [nx, ny] = q[(k + 1) % 4];
    const ax = px - cx, ay = py - cy, bx = nx - cx, by = ny - cy;
    const cross = (cx - px) * (ny - cy) - (cy - py) * (nx - cx);
    if (cross === 0 || (turn !== 0 && Math.sign(cross) !== turn)) return false; // not convex
    turn = Math.sign(cross);
    const cos = (ax * bx + ay * by) / (Math.hypot(ax, ay) * Math.hypot(bx, by));
    if (Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI < MIN_PROJECTED_CORNER_DEG) return false;
  }
  return true;
}

function modelUrl(name: string): string {
  return new URL(`./models/${name}`, document.baseURI).href;
}

async function matchPhoto(
  engine: RelockWorkerClient,
  mask: RegistrationMask,
  photo: HTMLImageElement,
  label: string,
  onStatus?: (message: string) => void,
  signal?: AbortSignal,
) {
  throwIfAborted(signal);
  await engine.setRenderImage(mask.canvas, signal);
  const status = (message: string) => onStatus?.(`${label}: ${message}`);
  status("matching board geometry…");
  const plausible = (r: any) => r && plausibleBoardQuad(r.H_display, mask.render_bbox);
  let result = await engine.lockFrame(photo, status, {
    scales: COARSE_SCALES,
    maxSide: 1200,
    topK: 4096,
    minCos: 0.8,
    minScore: 8,
    minInliers: 12,
  }, signal);
  if (!plausible(result)) {
    throwIfAborted(signal);
    status("trying a wider scale search…");
    result = await engine.lockFrame(photo, status, {
      scales: FULL_SCALES,
      maxSide: 1200,
      topK: 4096,
      minCos: 0.8,
      minScore: 8,
      minInliers: 12,
    }, signal);
  }
  if (!plausible(result)) throw new Error(`${label}: browser registration failed`);
  return result;
}

export async function registerExampleInBrowser(
  board: KicadPCB,
  views: BrowserRegistrationView[],
  onStatus?: (message: string) => void,
  signal?: AbortSignal,
): Promise<BrowserRegistrationView[]> {
  throwIfAborted(signal);
  const masks = await generateRegistrationMasks(board, onStatus, signal);
  onStatus?.("loading XFeat registration model in worker…");
  const engine = new RelockWorkerClient({
    models: {
      learned_rgb: modelUrl("xfeat_learn_steer_rgb01.onnx"),
      steerer: modelUrl("steerer.json"),
    },
    relock: {
      maxSideInitial: 1200,
      topKInitial: 4096,
      minCos: 0.8,
      minScore: 8,
      minInliers: 12,
    },
  });

  try {
    const executionProvider = await engine.init(signal);
    onStatus?.(`XFeat ready in worker (${executionProvider})`);

    const output: BrowserRegistrationView[] = [];
    const debugResults: any[] = [];
    for (const view of views) {
      throwIfAborted(signal);
      const photo = await loadImage(view.photo, signal);
      const mask = masks[view.side];
      const result = await matchPhoto(engine, mask, photo, view.label ?? view.id ?? view.side, onStatus, signal);
      output.push({
        ...view,
        H: Array.from(result.H_display),
        render_bbox: mask.render_bbox,
        match: {
          source: "browser-xfeat-worker",
          recipe: mask.metadata.recipe,
          execution_provider: executionProvider,
          scale: result.scale,
          inliers: result.inliers,
          matches: result.matches,
          spread: result.spread,
          score: result.score,
          steer_rotation: result.steerRot,
        },
      });
      debugResults.push({ side: view.side, result, mask: mask.metadata });
      onStatus?.(`${view.label ?? view.side}: registered with ${result.inliers} inliers`);
    }

    (window as any).__kistoneBrowserRegistration = { masks, results: debugResults };
    return output;
  } finally {
    engine.dispose(new DOMException("Registration worker finished", "AbortError"));
  }
}
