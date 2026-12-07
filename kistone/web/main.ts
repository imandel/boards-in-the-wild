import { listen } from "../vendor/kicanvas/src/base/events";
import { Color } from "../vendor/kicanvas/src/base/color";
import { Vec2 } from "../vendor/kicanvas/src/base/math";
import { CSS, css, html, provideContext } from "../vendor/kicanvas/src/base/web-components";
import { KiCanvasMouseMoveEvent, KiCanvasSelectEvent } from "../vendor/kicanvas/src/viewers/base/events";
import { Viewport } from "../vendor/kicanvas/src/viewers/base/viewport";
import { BoardViewer } from "../vendor/kicanvas/src/viewers/board/viewer";
import { LayerNames } from "../vendor/kicanvas/src/viewers/board/layers";
import { CircleSet, PolygonSet, PolylineSet } from "../vendor/kicanvas/src/graphics/webgl/vector";
import { KCBoardViewerElement } from "../vendor/kicanvas/src/kicanvas/elements/kc-board/viewer";
import { KCBoardAppElement } from "../vendor/kicanvas/src/kicanvas/elements/kc-board/app";
import "../vendor/kicanvas/src/kicanvas/elements/common/context-menu";
import { Project, type ProjectPage } from "../vendor/kicanvas/src/kicanvas/project";
import { LocalFileSystem } from "../vendor/kicanvas/src/kicanvas/services/vfs";
import { Preferences } from "../vendor/kicanvas/src/kicanvas/preferences";
import themes from "../vendor/kicanvas/src/kicanvas/themes";
import { sprites_url } from "../vendor/kicanvas/src/kicanvas/icons/sprites";
import { KCUIElement, KCUIIconElement } from "../vendor/kicanvas/src/kc-ui";
import { KicadPCB, type Theme } from "../vendor/kicanvas/src/kicad";
import kcUiStyles from "../vendor/kicanvas/src/kc-ui/kc-ui.css";
import { registerExampleInBrowser } from "./registration/browser-register";

type Rect = { x: number; y: number; w: number; h: number };
type BoardSide = "F" | "B";
type NetFocusShape =
  | { kind: "line"; a: [number, number]; b: [number, number] }
  | { kind: "quad"; points: [number, number][] }
  | { kind: "via"; outer: [number, number][]; inner?: [number, number][] };

type ViewConfig = {
  id?: string;
  label?: string;
  side?: BoardSide;
  photo: string;
  render?: string;
  H_render_to_photo?: number[] | number[][];
  render_bbox?: Rect;
  match?: Record<string, unknown>;
};

type RawConfig = {
  board: string;
  views?: ViewConfig[];
  browser_registration?: boolean;
} & ViewConfig;

type RuntimeViewConfig = Omit<ViewConfig, "H_render_to_photo" | "render_bbox"> & { H: number[]; render_bbox: Rect; side: BoardSide };
type RuntimeConfig = { board: string; views: RuntimeViewConfig[]; browserRegistration: boolean };
type StartupSource =
  | { kind: "example" }
  | {
      kind: "upload";
      board: File;
      photos: Array<{ side: BoardSide; file: File; label: string }>;
    };
type ViewPane = {
  config: RuntimeViewConfig;
  pane: HTMLDivElement;
  title: HTMLDivElement;
  stage: HTMLDivElement;
  photo: HTMLImageElement;
  canvas: HTMLCanvasElement;
  viewer: WarpedBoardViewer;
  photoScale: number;
  zoom: number;
  opacity: number;
};

KCUIIconElement.sprites_url = sprites_url;

const RENDER_SIZE = 1200;
const EMPTY_PREVIEW_SRC = "data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=";
const MIN_ZOOM = 0.25;
const MAX_ZOOM = 12;
const FOCUS_CANVAS_MAX_SIDE = 4096;
const FOCUS_CANVAS_MAX_PIXELS = 6_000_000;
let runtimeConfig: RuntimeConfig | null = null;

const statusEl = document.getElementById("status")!;
const selectionEl = document.getElementById("selection")!;
const launchEl = document.getElementById("launch") as HTMLElement;
const progressEl = document.getElementById("progress") as HTMLElement;
const progressMessageEl = document.getElementById("progressMessage") as HTMLElement;
const progressTrackEl = document.getElementById("progressTrack") as HTMLElement;
const progressFillEl = document.getElementById("progressFill") as HTMLElement;
const progressPercentEl = document.getElementById("progressPercent") as HTMLElement;
const progressTitleEl = document.getElementById("progressTitle") as HTMLElement;
const progressResetEl = document.getElementById("progressReset") as HTMLButtonElement;
const progressCancelEl = document.getElementById("progressCancel") as HTMLButtonElement;
const newSessionEl = document.getElementById("newSession") as HTMLButtonElement;
const TOTAL_PROGRESS_STAGES = 5;
let progressStage = 1;

function stageForStatus(message: string): number {
  const msg = message.toLowerCase();
  if (msg.startsWith("ready:") || msg.includes("loading kicanvas")) return 5;
  if (msg.includes("xfeat") || msg.includes("matching") || msg.includes("registered") || msg.includes("scale search")) return 4;
  if (msg.includes("registration geometry") || msg.includes("registration mask")) return 3;
  if (msg.includes("board") || msg.includes("parsing")) return 2;
  return 1;
}

function friendlyError(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  const message = raw.toLowerCase();
  if (message.includes("registration failed") || message.includes("no reliable")) {
    const side = /^([^:]+):/.exec(raw)?.[1];
    return `${side ? `${side} photo did not match. ` : "No reliable match. "}Use a sharp, straight-on photo with every board edge visible and minimal glare.`;
  }
  if (message.includes("edge.cuts") || message.includes("no geometry")) {
    return "The board file has no usable Edge.Cuts outline. Check the KiCad board outline and try again.";
  }
  if (message.includes("could not load photo") || message.includes("image")) {
    return "A photograph could not be read. Replace it with a JPEG, PNG, or WebP image and try again.";
  }
  if (message.includes("webgpu") || message.includes("execution provider") || message.includes("onnx")) {
    return "The registration model could not start. Use a current WebGPU-capable browser, then retry.";
  }
  if (message.includes("fetch") || message.includes("network")) {
    return "A required local asset could not be loaded. Check the connection, then retry.";
  }
  return `Registration stopped: ${raw}`;
}

function setProgressStage(stage: number) {
  progressStage = Math.max(progressStage, Math.min(TOTAL_PROGRESS_STAGES, stage));
  progressFillEl.style.transform = `scaleX(${progressStage / TOTAL_PROGRESS_STAGES})`;
  progressPercentEl.textContent = `${progressStage} / ${TOTAL_PROGRESS_STAGES}`;
  progressTrackEl.setAttribute("aria-valuenow", String(progressStage));
  progressTitleEl.textContent = `registering / stage ${progressStage}`;
}

function setStatus(msg: string) {
  statusEl.textContent = msg;
  if (!progressEl || progressEl.hidden) return;

  const isError = msg.startsWith("error:");
  const isReady = msg.startsWith("ready:");
  progressMessageEl.textContent = isError ? msg.slice(6).trim() : msg;
  if (!isError) setProgressStage(stageForStatus(msg));

  if (isError) {
    progressEl.classList.add("is-error");
    progressTitleEl.textContent = "registration stopped";
    progressResetEl.hidden = false;
    progressCancelEl.hidden = true;
  } else if (isReady) {
    newSessionEl.hidden = false;
    window.setTimeout(() => {
      progressEl.hidden = true;
    }, 220);
  }
}

function flat3(H: number[] | number[][]): number[] {
  if (Array.isArray(H[0])) {
    const h = H as number[][];
    return [h[0][0], h[0][1], h[0][2], h[1][0], h[1][1], h[1][2], h[2][0], h[2][1], h[2][2]];
  }
  return H as number[];
}

function normalizeConfig(raw: RawConfig): RuntimeConfig {
  const rawViews = raw.views?.length ? raw.views : [{
    id: raw.id,
    label: raw.label,
    side: raw.side,
    photo: raw.photo,
    render: raw.render,
    H_render_to_photo: raw.H_render_to_photo,
    render_bbox: raw.render_bbox,
    match: raw.match,
  }];
  return {
    board: raw.board,
    browserRegistration: raw.browser_registration === true,
    views: rawViews.map((view, idx) => ({
      ...view,
      id: view.id ?? `view-${idx + 1}`,
      label: view.label ?? (view.side === "B" ? "Back" : view.side === "F" ? "Front" : `View ${idx + 1}`),
      side: view.side ?? (idx === 0 ? "F" : "B"),
      H: view.H_render_to_photo ? flat3(view.H_render_to_photo) : [1, 0, 0, 0, 1, 0, 0, 0, 1],
      render_bbox: view.render_bbox ?? { x: 0, y: 0, w: RENDER_SIZE, h: RENDER_SIZE },
    })),
  };
}

function mat3Mul(a: number[], b: number[]): number[] {
  const o = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      o[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] + a[r * 3 + 1] * b[1 * 3 + c] + a[r * 3 + 2] * b[2 * 3 + c];
    }
  }
  return o;
}

function mat3Inv(m: number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const s = 1 / det;
  return [A * s, D * s, G * s, B * s, E * s, H * s, C * s, F * s, I * s];
}

function project(H: number[], x: number, y: number): [number, number] {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}

function homographyToMatrix3d(H: number[], scaleA = 1, scaleB = 1): string {
  // CSS matrix3d is column-major. This is the same convention used in the
  // sibling video overlay tracker.
  const m = [
    H[0] * scaleB / scaleA, H[3] * scaleB / scaleA, 0, H[6] / scaleA,
    H[1] * scaleB / scaleA, H[4] * scaleB / scaleA, 0, H[7] / scaleA,
    0, 0, 1, 0,
    H[2] * scaleB, H[5] * scaleB, 0, H[8],
  ];
  return `matrix3d(${m.map((v) => v.toPrecision(10)).join(",")})`;
}

function clientTransformFor(stage: HTMLElement, HcanvasToPhoto: number[], photoScale: number): number[] {
  const rect = stage.getBoundingClientRect();
  const SphotoToClient = [photoScale, 0, rect.left, 0, photoScale, rect.top, 0, 0, 1];
  return mat3Mul(SphotoToClient, HcanvasToPhoto);
}

function itemLabel(item: any): string {
  if (!item) return "none";
  if (item.reference) return `Footprint ${item.reference}`;
  if (item.netname) return `Net ${item.netname}`;
  return item.constructor?.name ?? String(item);
}

function basenameFromUrl(path: string): string {
  const url = new URL(path, window.location.href);
  const parts = url.pathname.split("/");
  return decodeURIComponent(parts.at(-1) || "board.kicad_pcb");
}

function mapUndefinedLayersByFootprintSide(text: string): string {
  // kicad-cli's Eagle import emits many bitmap/polygon silk pieces as
  // `UNDEFINED`. They live inside footprints, so infer their side from the
  // parent footprint layer instead of forcing everything to front silk.
  const footprintStarts = [...text.matchAll(/^\s*\(footprint\s/mg)].map((m) => m.index ?? 0);
  if (!footprintStarts.length) return text.replaceAll('"UNDEFINED"', '"F.SilkS"');

  let out = "";
  let cursor = 0;
  for (let i = 0; i < footprintStarts.length; i++) {
    const start = footprintStarts[i];
    const end = footprintStarts[i + 1] ?? text.length;
    out += text.slice(cursor, start).replaceAll('"UNDEFINED"', '"F.SilkS"');
    const block = text.slice(start, end);
    const footprintLayer = block.match(/\(layer\s+"([^"]+)"\)/)?.[1] ?? "F.Cu";
    const silkLayer = footprintLayer.startsWith("B.") ? "B.SilkS" : "F.SilkS";
    out += block.replaceAll('"UNDEFINED"', `"${silkLayer}"`);
    cursor = end;
  }
  out += text.slice(cursor).replaceAll('"UNDEFINED"', '"F.SilkS"');
  return out;
}

function sanitizeBoardText(text: string): string {
  text = mapUndefinedLayersByFootprintSide(text);
  // KiCanvas's parser doesn't understand a couple of KiCad 8/9 metadata fields
  // emitted by the Eagle import. Leaving them in produces thousands of giant
  // console warnings and can stall page initialization in Chromium.
  text = text.replace(/\s+\(duplicate_pad_numbers_are_jumpers\s+(?:yes|no)\)/g, "");
  text = text.replace(/\s+\(embedded_fonts\s+(?:yes|no)\)/g, "");
  text = text.replace(/\s+\((?:tenting|covering|plugging)\s+\(front\s+(?:yes|no)\)\s+\(back\s+(?:yes|no)\)\)/g, "");
  text = text.replace(/\s+\((?:capping|filling)\s+(?:yes|no)\)/g, "");
  text = text.replace(/\s+\(arrow_direction\s+\w+\)/g, "");

  // The Eagle importer also emits net references as `(net "GND")`. KiCanvas
  // expects normal KiCad net records: top-level `(net 1 "GND")` plus numeric
  // item references `(net 1)` / pad references `(net 1 "GND")`. Normalize this
  // in-memory so nets/tracks/pads become clickable and named in KiCanvas.
  const netNames = Array.from(text.matchAll(/\(net\s+"([^"]+)"\)/g), (m) => m[1]);
  const uniqueNetNames = [...new Set(netNames)].sort();
  if (uniqueNetNames.length) {
    const netNumber = new Map(uniqueNetNames.map((name, idx) => [name, idx + 1]));
    text = text.replace(/\(net\s+"([^"]+)"\)/g, (_all, name: string) => `(net ${netNumber.get(name)} "${name}")`);

    if (!/^\s*\(net\s+0\s+/m.test(text)) {
      const netDefs = [`\t(net 0 "")`, ...uniqueNetNames.map((name) => `\t(net ${netNumber.get(name)} "${name}")`)].join("\n");
      const insertAt = text.search(/\n\s*\((footprint|segment|via|zone|gr_)/);
      if (insertAt !== -1) {
        text = `${text.slice(0, insertAt)}\n${netDefs}${text.slice(insertAt)}`;
      }
    }
  }

  return text;
}

function fillThemeColors(value: any, color: Color) {
  if (!value || typeof value !== "object") return;
  for (const [key, child] of Object.entries(value)) {
    if (child instanceof Color) value[key] = color.copy();
    else if (child && typeof child === "object") fillThemeColors(child, color);
  }
}

function applyPhotoOverlayTheme(theme: any) {
  const c = (value: string) => Color.from_css(value);

  // Chrome is neutral; layer data is not. Start from a quiet fallback, then
  // assign a bounded drafting palette to every meaningful board layer.
  fillThemeColors(theme, c("rgba(166, 172, 169, 0.34)"));

  theme.background = Color.transparent_black;
  theme.anchor = c("rgba(230, 178, 78, 0.95)");
  theme.aux_items = c("rgba(232, 233, 226, 0.78)");

  // Copper sides remain immediately legible: warm copper front, steel-blue back.
  theme.copper.f = c("rgba(216, 117, 50, 0.78)");
  theme.copper.b = c("rgba(76, 133, 164, 0.62)");
  const internalCopper = [
    "rgba(111, 139, 91, 0.58)",
    "rgba(145, 94, 67, 0.58)",
    "rgba(111, 93, 139, 0.58)",
    "rgba(73, 124, 132, 0.58)",
    "rgba(172, 133, 63, 0.58)",
    "rgba(142, 91, 104, 0.58)",
  ];
  for (let index = 1; index <= 30; index++) {
    theme.copper[`in${index}`] = c(internalCopper[(index - 1) % internalCopper.length]);
  }

  // Fabrication layers use related but distinguishable print/drafting inks.
  theme.f_silks = c("rgba(240, 235, 220, 0.92)");
  theme.b_silks = c("rgba(174, 182, 193, 0.72)");
  theme.f_mask = c("rgba(135, 70, 89, 0.34)");
  theme.b_mask = c("rgba(58, 101, 105, 0.32)");
  theme.f_paste = c("rgba(219, 191, 133, 0.48)");
  theme.b_paste = c("rgba(141, 161, 174, 0.44)");
  theme.f_fab = c("rgba(98, 147, 125, 0.52)");
  theme.b_fab = c("rgba(101, 120, 145, 0.50)");
  theme.f_crtyd = c("rgba(150, 92, 123, 0.52)");
  theme.b_crtyd = c("rgba(104, 91, 137, 0.50)");
  theme.f_adhes = c("rgba(167, 111, 64, 0.52)");
  theme.b_adhes = c("rgba(86, 111, 135, 0.50)");
  theme.edge_cuts = c("rgba(222, 185, 87, 0.96)");

  theme.pad_through_hole = c("rgba(232, 174, 67, 0.88)");
  theme.pad_plated_hole = c("rgba(198, 122, 48, 0.82)");
  theme.via_through = c("rgba(213, 151, 57, 0.78)");
  theme.via_blind_buried = c("rgba(121, 101, 148, 0.72)");
  theme.via_micro = c("rgba(70, 132, 137, 0.72)");
  theme.via_hole = Color.transparent_black;
  theme.non_plated_hole = c("rgba(229, 229, 218, 0.82)");

  theme.cmts_user = c("rgba(96, 139, 143, 0.68)");
  theme.dwgs_user = c("rgba(190, 190, 181, 0.66)");
  theme.eco1_user = c("rgba(106, 139, 96, 0.66)");
  theme.eco2_user = c("rgba(163, 113, 82, 0.66)");
  const userLayers = [
    "rgba(183, 137, 65, 0.68)",
    "rgba(79, 127, 154, 0.68)",
    "rgba(109, 139, 91, 0.68)",
    "rgba(143, 91, 108, 0.68)",
    "rgba(116, 99, 145, 0.68)",
    "rgba(74, 126, 132, 0.68)",
    "rgba(170, 110, 70, 0.68)",
    "rgba(127, 133, 136, 0.68)",
    "rgba(193, 166, 105, 0.68)",
  ];
  for (let index = 1; index <= 9; index++) {
    theme[`user_${index}`] = c(userLayers[index - 1]);
  }

  theme.margin = c("rgba(137, 107, 149, 0.64)");
  theme.no_connect = c("rgba(211, 126, 69, 0.82)");
  theme.footprint_text_invisible = c("rgba(205, 205, 195, 0.46)");
  theme.cursor = c("rgba(248, 248, 242, 0.96)");
  theme.drc_error = c("rgba(213, 115, 107, 0.88)");
  theme.drc_warning = c("rgba(211, 163, 72, 0.88)");
  theme.drc_exclusion = c("rgba(175, 180, 177, 0.70)");
  theme.ratsnest = c("rgba(211, 163, 72, 0.58)");
  theme.worksheet = Color.transparent_black;
  theme.grid = Color.transparent_black;
  theme.grid_axes = Color.transparent_black;
  return theme;
}

function cloneThemeValue<T>(value: T): T {
  if (value instanceof Color) return value.copy() as T;
  if (Array.isArray(value)) return value.map(cloneThemeValue) as T;
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, cloneThemeValue(v)])) as T;
  }
  return value;
}

function installOverlayTheme(): Theme {
  const originalByName = themes.by_name.bind(themes);
  const overlay = cloneThemeValue(originalByName("kicad")) as Theme;
  overlay.name = "kistone";
  overlay.friendly_name = "KiStone";
  applyPhotoOverlayTheme(overlay.board);
  fillThemeColors(overlay.schematic, Color.from_css("rgb(165, 170, 167)"));
  overlay.schematic.background = Color.from_css("rgb(17, 18, 20)");
  overlay.schematic.cursor = Color.from_css("rgb(236, 239, 237)");
  overlay.schematic.erc_error = Color.from_css("rgb(213, 115, 107)");
  overlay.schematic.erc_warning = Color.from_css("rgb(211, 163, 72)");
  overlay.schematic.brightened = Color.from_css("rgb(228, 182, 94)");

  (themes as any).default = overlay;
  (themes as any).by_name = (name: string) => (name === "kistone" ? overlay : originalByName(name));
  (themes as any).list = () => [overlay];
  Preferences.INSTANCE.theme = overlay;
  return overlay;
}

const OVERLAY_THEME = installOverlayTheme();

class WarpedBoardViewer extends BoardViewer {
  screenTransform: number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  activeNetNumber: number | null = null;
  lastClientX = 0;
  lastClientY = 0;
  private renderBBox: Rect | null = null;
  private webglShaders: { circle: any; polygon: any; polyline: any } | null = null;

  override async setup() {
    this.renderer = this.disposables.add(this.create_renderer(this.canvas));
    await this.renderer.setup();
    // KiCanvas's WebGL primitive shader statics are process-wide, but each
    // canvas has its own WebGL context. Remember the shader programs created
    // for this viewer and restore them before any retained layer is rebuilt.
    this.webglShaders = {
      circle: CircleSet.shader,
      polygon: PolygonSet.shader,
      polyline: PolylineSet.shader,
    };
    this.viewport = this.disposables.add(new Viewport(this.renderer, () => this.on_viewport_change()));

    if (this.interactive) {
      // Keep KiCanvas picking/click listeners, but intentionally do NOT call
      // viewport.enable_pan_and_zoom(): the board camera must stay locked to
      // the static photo registration.
      this.disposables.add(listen(this.canvas, "mousemove", (e) => this.on_mouse_change(e)));
      this.disposables.add(listen(this.canvas, "click", () => {
        const items = this.layers.query_point(this.mouse_position);
        this.on_pick(this.mouse_position, items);
      }));
    }

    this.setup_finished.open();
  }

  private activateWebglContextShaders() {
    if (!this.webglShaders) return;
    CircleSet.shader = this.webglShaders.circle;
    PolygonSet.shader = this.webglShaders.polygon;
    PolylineSet.shader = this.webglShaders.polyline;
  }

  override paint(): void {
    this.activateWebglContextShaders();
    super.paint();
  }

  updateMouseFromClient(clientX: number, clientY: number): Vec2 | null {
    this.lastClientX = clientX;
    this.lastClientY = clientY;
    const inv = mat3Inv(this.screenTransform);
    if (!inv) return null;
    const [lx, ly] = project(inv, clientX, clientY);
    const newPosition = this.viewport.camera.screen_to_world(new Vec2(lx, ly));
    if (this.mouse_position.x !== newPosition.x || this.mouse_position.y !== newPosition.y) {
      this.mouse_position.set(newPosition);
      this.dispatchEvent(new KiCanvasMouseMoveEvent(this.mouse_position));
    }
    return newPosition;
  }

  pickAtClient(clientX: number, clientY: number): boolean {
    const world = this.updateMouseFromClient(clientX, clientY);
    if (!world || !this.layers) return false;
    const hits = Array.from(this.layers.query_point(world));
    if (!hits.length) return false;

    // In photo-overlay mode component clicks should feel direct. KiCanvas's
    // stock picker opens a context menu when a footprint and a pad/track net
    // overlap, which makes component clicks look like they did nothing. Prefer
    // the topmost footprint bbox when the click intersects one; pure trace/pad
    // clicks still fall through to KiCanvas's normal net picker.
    const seen = new Set<any>();
    const footprints: any[] = [];
    for (const hit of hits) {
      const item = hit.bbox.context;
      if (item?.reference && !seen.has(item)) {
        seen.add(item);
        footprints.push(item);
      }
    }
    if (footprints.length) {
      this.handleItemClick(footprints[0]);
      return true;
    }

    this.on_pick(world, hits[Symbol.iterator]() as any);
    return true;
  }

  protected override on_mouse_change(e: MouseEvent) {
    this.updateMouseFromClient(e.clientX, e.clientY);
  }

  lockToRenderBBox(renderBBox: Rect) {
    this.renderBBox = renderBBox;
    const edge = this.layers.by_name(LayerNames.edge_cuts)?.bbox;
    if (!edge?.valid) {
      // Avoid recursive zoom_to_board() fallback; just keep KiCanvas's current
      // camera if edge cuts failed to paint.
      this.draw();
      return;
    }

    const zX = renderBBox.w / edge.w;
    const zY = renderBBox.h / edge.h;
    const z = (zX + zY) / 2;
    this.viewport.camera.zoom = z;
    const dx = (renderBBox.x + renderBBox.w / 2 - RENDER_SIZE / 2) / z;
    const dy = (renderBBox.y + renderBBox.h / 2 - RENDER_SIZE / 2) / z;
    this.viewport.camera.center.set(
      edge.x + edge.w / 2 + (this.viewport.camera.flipped ? dx : -dx),
      edge.y + edge.h / 2 - dy,
    );
    this.draw();
  }

  override zoom_to_page(): void {
    if (this.renderBBox) {
      this.lockToRenderBBox(this.renderBBox);
    } else {
      super.zoom_to_page();
    }
  }

  override zoom_to_board(): void {
    if (this.renderBBox) {
      this.lockToRenderBBox(this.renderBBox);
    } else {
      super.zoom_to_board();
    }
  }

  override zoom_to_selection(): void {
    // Do not let the built-in toolbar change KiCanvas's internal camera: the
    // photo registration assumes a frozen board-canvas camera. Outer zoom/pan
    // belongs to the wrapper.
    if (this.renderBBox) {
      this.lockToRenderBBox(this.renderBBox);
    } else {
      super.zoom_to_selection();
    }
  }

  protected override on_draw() {
    this.activateWebglContextShaders();
    // Keep the WebGL backing buffer transparent. KiCanvas's WebGL renderer only
    // applies clearColor during setup, so make the invariant explicit here.
    (this.renderer as any).gl?.clearColor(0, 0, 0, 0);
    super.on_draw();
  }

  private netNumberFor(item: any): number | null {
    if (!item || !("net" in item)) return null;
    return typeof item.net === "number" ? item.net : (item.net?.number ?? null);
  }

  override handleItemClick(item: unknown) {
    const net = this.netNumberFor(item as any);
    if ((item as any)?.reference) {
      this.activeNetNumber = null;
      super.handleItemClick(item);
      return;
    }
    if (net != null) {
      // Net/path clicks should not leave a previous component focus active.
      this.select(null);
      this.highlight_net(net);
      return;
    }
    this.activeNetNumber = null;
    super.handleItemClick(item);
    this.dispatchEvent(new CustomEvent("overlay:net-highlight", { detail: { net: null } }));
  }

  applyNetHighlight(net: number, dispatch = false) {
    this.activeNetNumber = net;
    this.activateWebglContextShaders();
    super.highlight_net(net);
    const overlay = this.layers.overlay;
    if (overlay.graphics) {
      overlay.opacity = 1;
      overlay.graphics.composite_operation = "source-over";
    }
    if (dispatch) this.dispatchEvent(new CustomEvent("overlay:net-highlight", { detail: { net } }));
  }

  override highlight_net(net: number) {
    this.applyNetHighlight(net, true);
  }

  clearNetHighlight(dispatch = false) {
    this.activeNetNumber = null;
    this.layers?.overlay?.clear();
    this.draw();
    if (dispatch) this.dispatchEvent(new CustomEvent("overlay:net-highlight", { detail: { net: null } }));
  }

  protected override paint_selected() {
    // The DOM focus overlay draws selection. Keep KiCanvas's overlay layer clear
    // so the selected component never gets filled/washed out over the photo.
    this.layers.overlay.clear();
    this.draw();
  }
}

class WarpedBoardViewerElement extends KCBoardViewerElement {
  private viewsContainer!: HTMLDivElement;
  private primaryPaneEl!: HTMLDivElement;
  private primaryTitle!: HTMLDivElement;
  private stage!: HTMLDivElement;
  private photo!: HTMLImageElement;
  private focusCanvas!: HTMLCanvasElement;
  private overlayControls!: HTMLDivElement;
  private opacityInput!: HTMLInputElement;
  private opacityOutput!: HTMLOutputElement;
  private fitButton!: HTMLButtonElement;
  private contextMenu!: any;
  private resizeObserver?: ResizeObserver;
  declare viewer: WarpedBoardViewer;
  private panes: ViewPane[] = [];
  private opacity = 0.72;
  private panListenerInstalled = false;
  private overlayControlsInstalled = false;
  private activePan: { pane: ViewPane; lastX: number; lastY: number; moved: boolean } | null = null;
  private suppressNextClick = false;
  private selectedItem: any = null;
  private highlightedNet: number | null = null;
  private focusRaf = 0;
  private syncingSelection = false;
  private syncingPanZoom = false;
  private syncPanZoomRaf = 0;
  private pendingPanZoomSource: ViewPane | null = null;
  private panSyncSource: ViewPane | null = null;
  private panSyncReleaseRaf = 0;
  private suppressScrollSync = new Set<ViewPane>();

  protected override make_viewer(): WarpedBoardViewer {
    // Apply the photo-overlay theme before viewer.setup(), otherwise WebGL's
    // initial clearColor is the normal opaque KiCanvas background.
    const viewer = new WarpedBoardViewer(this.canvas, !this.disableinteraction, OVERLAY_THEME.board);
    viewer.contextMenuCallback = (_screenX, _screenY, items, onSelect) => {
      // BoardViewer's default context-menu coordinates are canvas-local. Under
      // CSS perspective warp they are not viewport/client coordinates, so use
      // the last raw mouse event position instead.
      this.contextMenu?.show(viewer.lastClientX, viewer.lastClientY, items, onSelect);
    };
    return viewer;
  }

  override render() {
    this.photo = html`<img class="photo" alt="PCB photo" />` as HTMLImageElement;
    this.canvas = html`<canvas class="boardCanvas"></canvas>` as HTMLCanvasElement;
    this.focusCanvas = html`<canvas id="focusCanvas"></canvas>` as HTMLCanvasElement;
    this.opacityInput = html`<input id="overlayOpacity" type="range" min="0" max="1" step="0.01" value="${this.opacity}" aria-label="Board overlay opacity" aria-valuetext="72 percent" />` as HTMLInputElement;
    this.opacityOutput = html`<output id="overlayOpacityValue" for="overlayOpacity">72%</output>` as HTMLOutputElement;
    this.fitButton = html`<button id="overlayFit" type="button">Fit</button>` as HTMLButtonElement;
    this.overlayControls = html`<div id="overlayControls" role="toolbar" aria-label="Photo overlay controls">
      <label for="overlayOpacity"><span>Opacity</span>${this.opacityInput}${this.opacityOutput}</label>
      ${this.fitButton}
    </div>` as HTMLDivElement;
    this.contextMenu = html`<kc-context-menu></kc-context-menu>`;
    this.stage = html`<div class="stage controlStage">${this.photo}${this.canvas}</div>` as HTMLDivElement;
    this.primaryTitle = html`<div class="paneTitle"></div>` as HTMLDivElement;
    this.primaryPaneEl = html`<div id="controlPane" class="viewPane">${this.primaryTitle}${this.stage}</div>` as HTMLDivElement;
    this.viewsContainer = html`<div id="views">${this.primaryPaneEl}</div>` as HTMLDivElement;

    this.patchCanvasForWarp(this.canvas);

    return html`<style>
        :host {
          display: block;
          touch-action: none;
          width: 100%;
          height: 100%;
          overflow: hidden;
          position: relative;
          background: #000;
        }
        #views {
          width: 100%;
          height: 100%;
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
          gap: 1px;
          background: var(--resizer-bg, #282634);
        }
        .viewPane {
          min-width: 0;
          min-height: 0;
          overflow: auto;
          position: relative;
          background: #000;
          touch-action: none;
        }
        .paneTitle {
          position: absolute;
          left: 0;
          top: 0;
          z-index: 4;
          display: inline-block;
          margin: 0.5em;
          padding: 0.35em 0.55em;
          color: var(--button-toolbar-fg);
          background: var(--button-toolbar-bg);
          border: 1px solid var(--panel-border, #303438);
          border-radius: 0;
          box-shadow: none;
          font-size: 0.82em;
          font-weight: 300;
          user-select: none;
          pointer-events: none;
        }
        .stage {
          position: relative;
          transform-origin: 0 0;
          background: #000;
          visibility: hidden;
          opacity: 0;
          overflow: hidden;
        }
        .photo {
          position: absolute;
          left: 0;
          top: 0;
          display: block;
          user-select: none;
          pointer-events: none;
          z-index: 0;
        }
        .boardCanvas {
          position: absolute;
          left: 0;
          top: 0;
          width: ${RENDER_SIZE}px;
          height: ${RENDER_SIZE}px;
          transform-origin: 0 0;
          opacity: 0;
          visibility: hidden;
          touch-action: none;
          pointer-events: none;
          z-index: 1;
        }
        #focusCanvas {
          position: fixed;
          left: 0;
          top: 0;
          pointer-events: none;
          z-index: 20;
        }
        #overlayControls {
          position: fixed;
          left: 12px;
          top: 12px;
          z-index: 30;
          display: flex;
          visibility: hidden;
          align-items: center;
          gap: 0.5em;
          padding: 0.5em;
          color: var(--button-toolbar-fg);
          background: var(--button-toolbar-bg);
          border: 1px solid var(--panel-border, #303438);
          border-radius: 0;
          box-shadow: none;
          pointer-events: auto;
          user-select: none;
        }
        #overlayControls label {
          display: inline-flex;
          align-items: center;
          gap: 0.5em;
          color: var(--button-toolbar-fg);
          font-size: 0.9em;
          font-weight: 300;
          white-space: nowrap;
        }
        #overlayControls input[type="range"] {
          appearance: none;
          width: 112px;
          height: 20px;
          margin: 0;
          padding: 0;
          background: transparent;
          cursor: ew-resize;
        }
        #overlayControls input[type="range"]::-webkit-slider-runnable-track {
          box-sizing: border-box;
          height: 4px;
          border: 1px solid var(--input-range-bg);
          border-radius: 0;
          background: var(--input-bg);
        }
        #overlayControls input[type="range"]::-webkit-slider-thumb {
          appearance: none;
          width: 6px;
          height: 14px;
          margin-top: -5px;
          border: 1px solid var(--input-bg);
          border-radius: 0;
          background: var(--input-range-fg);
        }
        #overlayControls input[type="range"]::-moz-range-track {
          box-sizing: border-box;
          height: 4px;
          border: 1px solid var(--input-range-bg);
          border-radius: 0;
          background: var(--input-bg);
        }
        #overlayControls input[type="range"]::-moz-range-thumb {
          box-sizing: border-box;
          width: 6px;
          height: 14px;
          border: 1px solid var(--input-bg);
          border-radius: 0;
          background: var(--input-range-fg);
        }
        #overlayControls input[type="range"]:hover::-webkit-slider-runnable-track,
        #overlayControls input[type="range"]:focus-visible::-webkit-slider-runnable-track {
          border-color: var(--input-range-hover-bg);
        }
        #overlayControls input[type="range"]:hover::-webkit-slider-thumb,
        #overlayControls input[type="range"]:focus-visible::-webkit-slider-thumb {
          background: var(--input-range-hover-bg);
        }
        #overlayControls input[type="range"]:focus-visible {
          outline: 1px solid var(--input-accent);
          outline-offset: 2px;
        }
        #overlayOpacityValue {
          min-width: 4ch;
          color: var(--button-toolbar-hover-fg);
          font-family: ui-monospace, "SFMono-Regular", Consolas, monospace;
          font-size: 0.78em;
          font-variant-numeric: tabular-nums;
          text-align: right;
        }
        #overlayControls button {
          appearance: none;
          border: 1px solid var(--panel-border, #303438);
          border-radius: 0;
          padding: 0.5em;
          color: var(--button-toolbar-fg);
          background: var(--button-toolbar-bg);
          font: inherit;
          font-size: 0.9em;
          font-weight: 300;
          cursor: pointer;
        }
        #overlayControls button:hover {
          color: var(--button-toolbar-hover-fg);
          background: var(--button-toolbar-hover-bg);
        }
        #overlayControls button:focus-visible {
          outline: 1px solid var(--input-accent);
          outline-offset: -1px;
        }
      </style>${this.viewsContainer}${this.focusCanvas}${this.overlayControls}${this.contextMenu}`;
  }

  override async load(src: ProjectPage) {
    this.loaded = false;
    // The Eagle import includes board dimension drawings; they are useful CAD
    // annotations but not part of the physical board in the photo.
    const doc: any = src.document;
    if (Array.isArray(doc?.drawings)) {
      doc.drawings = doc.drawings.filter((d: any) => d.constructor?.name !== "Dimension");
    }
    await super.load(src);
    await this.viewer.loaded;
    await this.configureWarpedCanvas(src);
  }

  override disconnectedCallback() {
    this.resizeObserver?.disconnect();
    super.disconnectedCallback();
  }

  private patchCanvasForWarp(canvas: HTMLCanvasElement) {
    // KiCanvas's WebGL renderer asks for alpha:false. Force alpha:true so the
    // board canvas can be transparent over the photo.
    const originalGetContext = canvas.getContext.bind(canvas) as HTMLCanvasElement["getContext"];
    (canvas as any).getContext = (type: string, attrs?: any) => {
      if (type === "webgl2") return originalGetContext(type as any, { ...(attrs || {}), alpha: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
      return originalGetContext(type as any, attrs);
    };

    // KiCanvas/WebGL sizes itself from getBoundingClientRect(). After a CSS
    // perspective transform that rect is the transformed AABB, not the source
    // render size. Pin renderer sizing to the unwarped render coordinate system.
    (canvas as any).getBoundingClientRect = () => ({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: RENDER_SIZE,
      bottom: RENDER_SIZE,
      width: RENDER_SIZE,
      height: RENDER_SIZE,
      toJSON() { return this; },
    });
  }

  private async configureWarpedCanvas(src: ProjectPage) {
    const config = runtimeConfig;
    if (!config?.views.length) throw new Error("runtime config was not loaded");

    this.overlayControls.style.visibility = "hidden";
    this.panes = [];
    this.viewsContainer.querySelectorAll(".viewPane.extra").forEach((el) => el.remove());

    this.panes.push(await this.createPane(config.views[0], src, true));
    for (const view of config.views.slice(1)) {
      this.panes.push(await this.createPane(view, src, false));
    }
    this.viewsContainer.style.gridTemplateColumns = `repeat(${this.panes.length}, minmax(0, 1fr))`;

    await Promise.all(this.panes.map((pane) => pane.photo.decode().catch(() => undefined)));
    for (const pane of this.panes) {
      this.configureViewerForPane(pane);
      this.installPaneListeners(pane);
      this.applyWarp(pane);
      pane.stage.style.visibility = "visible";
      pane.stage.style.opacity = "1";
      pane.canvas.style.visibility = "visible";
    }

    this.overlayControls.style.visibility = "visible";
    this.resizeObserver?.disconnect();
    this.resizeObserver = new ResizeObserver(() => this.applyWarp());
    this.resizeObserver.observe(this);
    window.addEventListener("scroll", () => this.applyWarp(), { passive: true });
    if (!this.panListenerInstalled) {
      window.addEventListener("mousemove", (e) => this.onPanMouseMove(e));
      window.addEventListener("mouseup", () => this.onPanMouseUp());
      this.panListenerInstalled = true;
    }
    this.installOverlayControls();
    this.fitRenderOverlayBounds();
    for (const delay of [0, 250, 750, 1500, 3000]) {
      window.setTimeout(() => this.stabilizeAllPaneRendering(), delay);
    }
    setStatus(`ready: ${this.panes.length} photo${this.panes.length === 1 ? "" : "s"} + full KiCanvas UI`);
  }

  private async createPane(viewConfig: RuntimeViewConfig, src: ProjectPage, primary: boolean): Promise<ViewPane> {
    let paneEl: HTMLDivElement;
    let title: HTMLDivElement;
    let stage: HTMLDivElement;
    let photo: HTMLImageElement;
    let canvas: HTMLCanvasElement;
    let viewer: WarpedBoardViewer;

    if (primary) {
      paneEl = this.primaryPaneEl;
      title = this.primaryTitle;
      stage = this.stage;
      photo = this.photo;
      canvas = this.canvas;
      viewer = this.viewer;
    } else {
      photo = html`<img class="photo" alt="PCB photo" />` as HTMLImageElement;
      canvas = html`<canvas class="boardCanvas"></canvas>` as HTMLCanvasElement;
      title = html`<div class="paneTitle"></div>` as HTMLDivElement;
      stage = html`<div class="stage">${photo}${canvas}</div>` as HTMLDivElement;
      paneEl = html`<div class="viewPane extra">${title}${stage}</div>` as HTMLDivElement;
      this.viewsContainer.appendChild(paneEl);
      this.patchCanvasForWarp(canvas);
      viewer = this.addDisposable(new WarpedBoardViewer(canvas, !this.disableinteraction, OVERLAY_THEME.board));
      viewer.contextMenuCallback = (_screenX, _screenY, items, onSelect) => {
        this.contextMenu?.show(viewer.lastClientX, viewer.lastClientY, items, onSelect);
      };
      await viewer.setup();
      await viewer.load(src.document);
      await viewer.loaded;
    }

    title.textContent = viewConfig.label ?? (viewConfig.side === "B" ? "Back" : "Front");
    paneEl.dataset["viewId"] = viewConfig.id ?? "";
    paneEl.dataset["side"] = viewConfig.side;
    stage.style.visibility = "hidden";
    stage.style.opacity = "0";
    canvas.style.visibility = "hidden";
    canvas.style.opacity = "0";
    paneEl.scrollLeft = 0;
    paneEl.scrollTop = 0;
    photo.src = viewConfig.photo;

    return { config: viewConfig, pane: paneEl, title, stage, photo, canvas, viewer, photoScale: 1, zoom: 1, opacity: this.opacity };
  }

  private configureViewerForPane(pane: ViewPane) {
    const viewer = pane.viewer;
    viewer.theme = OVERLAY_THEME.board;
    viewer.renderer.background_color = Color.transparent_black;
    (viewer.renderer as any).gl?.clearColor(0, 0, 0, 0);
    const desiredFlip = pane.config.side === "B";
    if (viewer.viewport.camera.flipped !== desiredFlip) {
      viewer.flip_view();
    } else {
      viewer.paint();
    }
    viewer.page_opacity = 0;
    viewer.grid_opacity = 0;
    const drawingSheet = viewer.layers.by_name(LayerNames.drawing_sheet);
    if (drawingSheet) {
      drawingSheet.visible = false;
      drawingSheet.opacity = 0;
      drawingSheet.clear();
    }
    const gridLayer = viewer.layers.by_name(LayerNames.grid);
    if (gridLayer) {
      gridLayer.visible = false;
      gridLayer.opacity = 0;
      gridLayer.clear();
    }

    for (const layer of viewer.layers.in_order()) {
      const name = String(layer.name);
      if ([LayerNames.f_fab, LayerNames.b_fab, LayerNames.f_crtyd, LayerNames.b_crtyd, LayerNames.dwgs_user, LayerNames.cmts_user].includes(layer.name as LayerNames)) {
        layer.opacity = 0;
      }
      const isFront = name.startsWith("F.") || name.includes(":Front");
      const isBack = name.startsWith("B.") || name.includes(":Back");
      const isInner = /^In\d+\.Cu$/.test(name) || name.includes(":Inner");
      if (pane.config.side === "F" && (isBack || isInner)) layer.visible = false;
      if (pane.config.side === "B") {
        if (isFront || isInner) layer.visible = false;
        if (isBack) layer.visible = true;
      }
    }

    viewer.lockToRenderBBox(pane.config.render_bbox);
    this.installViewerSelectionListeners(pane);
  }

  private applyPaneLayerSettings(pane: ViewPane) {
    const viewer = pane.viewer;
    viewer.page_opacity = 0;
    viewer.grid_opacity = 0;
    const drawingSheet = viewer.layers.by_name(LayerNames.drawing_sheet);
    if (drawingSheet) {
      drawingSheet.visible = false;
      drawingSheet.opacity = 0;
      drawingSheet.clear();
    }
    const gridLayer = viewer.layers.by_name(LayerNames.grid);
    if (gridLayer) {
      gridLayer.visible = false;
      gridLayer.opacity = 0;
      gridLayer.clear();
    }

    for (const layer of viewer.layers.in_order()) {
      const name = String(layer.name);
      if ([LayerNames.f_fab, LayerNames.b_fab, LayerNames.f_crtyd, LayerNames.b_crtyd, LayerNames.dwgs_user, LayerNames.cmts_user].includes(layer.name as LayerNames)) {
        layer.opacity = 0;
      }
      const isFront = name.startsWith("F.") || name.includes(":Front");
      const isBack = name.startsWith("B.") || name.includes(":Back");
      const isInner = /^In\d+\.Cu$/.test(name) || name.includes(":Inner");
      if (pane.config.side === "F" && (isBack || isInner)) layer.visible = false;
      if (pane.config.side === "B") {
        if (isFront || isInner) layer.visible = false;
        if (isBack) layer.visible = true;
      }
    }
  }

  private stabilizePaneRendering(pane: ViewPane) {
    const desiredFlip = pane.config.side === "B";
    pane.viewer.flip_view();
    pane.viewer.flip_view();
    if (pane.viewer.viewport.camera.flipped !== desiredFlip) pane.viewer.flip_view();
    this.applyPaneLayerSettings(pane);
    pane.viewer.lockToRenderBBox(pane.config.render_bbox);
  }

  private stabilizeAllPaneRendering() {
    for (const pane of this.panes) this.stabilizePaneRendering(pane);
    this.applyWarp();
  }

  private installViewerSelectionListeners(pane: ViewPane) {
    if ((pane.viewer as any).__overlaySelectionInstalled) return;
    (pane.viewer as any).__overlaySelectionInstalled = true;
    pane.viewer.addEventListener(KiCanvasSelectEvent.type, (e: Event) => {
      if (this.syncingSelection) return;
      const item = (e as KiCanvasSelectEvent).detail.item;
      this.selectedItem = item ?? null;
      if (item) this.highlightedNet = null;
      selectionEl.textContent = item ? `selected: ${itemLabel(item)}` : "";
      this.syncSelectionToPanes(pane, item ?? null);
      this.updateFocusAnimation();
    });
    pane.viewer.addEventListener("overlay:net-highlight", (e: Event) => {
      if (this.syncingSelection) return;
      const net = (e as CustomEvent).detail.net as number | null;
      this.highlightedNet = net;
      if (net == null) {
        // Clearing a net highlight should not erase an active component
        // selection/focus. Component selection is driven by KiCanvasSelectEvent.
        if (!this.selectedItem) {
          selectionEl.textContent = "";
          this.syncNetToPanes(pane, null);
        }
        this.updateFocusAnimation();
        return;
      }

      this.selectedItem = null;
      const name = this.viewer.board?.nets[net]?.name ?? `#${net}`;
      selectionEl.textContent = `selected: Net ${name}`;
      this.syncNetToPanes(pane, net);
      this.updateFocusAnimation();
    });
  }

  private syncSelectionToPanes(source: ViewPane, item: any) {
    this.syncingSelection = true;
    try {
      for (const pane of this.panes) {
        if (pane === source) continue;
        pane.viewer.clearNetHighlight(false);
        pane.viewer.select(item ?? null);
      }
      if (source.viewer !== this.viewer && item) this.viewer.select(item);
    } finally {
      this.syncingSelection = false;
    }
  }

  private syncNetToPanes(source: ViewPane, net: number | null) {
    this.syncingSelection = true;
    try {
      for (const pane of this.panes) {
        if (pane === source) continue;
        pane.viewer.select(null);
        if (net == null) pane.viewer.clearNetHighlight(false);
        else pane.viewer.applyNetHighlight(net, false);
      }
      if (source.viewer !== this.viewer) {
        this.viewer.select(null);
        if (net == null) this.viewer.clearNetHighlight(false);
        else this.viewer.applyNetHighlight(net, false);
      }
    } finally {
      this.syncingSelection = false;
    }
  }

  private installPaneListeners(pane: ViewPane) {
    if ((pane.pane as any).__overlayInstalled) return;
    (pane.pane as any).__overlayInstalled = true;
    pane.pane.addEventListener("wheel", (e) => this.onWheel(e, pane), { passive: false });
    pane.pane.addEventListener("mousemove", (e) => pane.viewer.updateMouseFromClient(e.clientX, e.clientY));
    pane.pane.addEventListener("mousedown", (e) => this.onPanMouseDown(e, pane));
    pane.pane.addEventListener("click", (e) => this.onPaneClick(e, pane));
    pane.pane.addEventListener("scroll", () => this.onPaneScroll(pane), { passive: true });
  }

  private installOverlayControls() {
    if (this.overlayControlsInstalled) return;
    this.overlayControlsInstalled = true;
    this.opacityInput.addEventListener("input", () => {
      this.setOverlayOpacity(Number(this.opacityInput.value));
    });
    this.setOverlayOpacity(this.opacity);
    this.fitButton.addEventListener("click", (e) => {
      e.preventDefault();
      this.fitRenderOverlayBounds();
    });
    for (const type of ["mousedown", "mouseup", "click", "dblclick", "pointerdown", "pointerup", "contextmenu", "wheel"]) {
      this.overlayControls.addEventListener(type, (e) => e.stopPropagation(), { passive: true });
    }
  }

  setOverlayOpacity(value: number) {
    this.opacity = Math.max(0, Math.min(1, value));
    const percent = Math.round(this.opacity * 100);
    if (this.opacityInput) {
      this.opacityInput.value = String(this.opacity);
      this.opacityInput.setAttribute("aria-valuetext", `${percent} percent`);
    }
    if (this.opacityOutput) this.opacityOutput.value = `${percent}%`;
    for (const pane of this.panes) {
      pane.opacity = this.opacity;
      pane.canvas.style.opacity = String(this.opacity);
    }
  }

  setOverlayZoom(value: number, anchor?: { clientX: number; clientY: number }) {
    const pane = this.panes[0];
    if (pane) this.setPaneZoom(pane, value, anchor);
  }

  private onPaneScroll(pane: ViewPane) {
    this.applyWarp(pane, false);
    if (this.syncingPanZoom || this.suppressScrollSync.has(pane)) return;
    if (this.panSyncSource && pane !== this.panSyncSource) return;
    this.requestPanZoomSync(pane);
  }

  private setPaneScroll(pane: ViewPane, left: number, top: number, suppressSync = false) {
    const maxScrollX = Math.max(0, pane.stage.clientWidth - pane.pane.clientWidth);
    const maxScrollY = Math.max(0, pane.stage.clientHeight - pane.pane.clientHeight);
    if (suppressSync) {
      this.suppressScrollSync.add(pane);
      window.setTimeout(() => this.suppressScrollSync.delete(pane), 80);
    }
    pane.pane.scrollLeft = Math.max(0, Math.min(maxScrollX, left));
    pane.pane.scrollTop = Math.max(0, Math.min(maxScrollY, top));
  }

  private paneViewportCenterNorm(pane: ViewPane): [number, number] | null {
    const stageW = pane.stage.clientWidth || Math.round((pane.photo.naturalWidth || 1) * pane.photoScale);
    const stageH = pane.stage.clientHeight || Math.round((pane.photo.naturalHeight || 1) * pane.photoScale);
    if (!stageW || !stageH) return null;
    return [
      Math.max(0, Math.min(1, (pane.pane.scrollLeft + pane.pane.clientWidth / 2) / stageW)),
      Math.max(0, Math.min(1, (pane.pane.scrollTop + pane.pane.clientHeight / 2) / stageH)),
    ];
  }

  private centerPaneOnNormalizedPoint(pane: ViewPane, center: [number, number], suppressSync = false) {
    const stageW = pane.stage.clientWidth || Math.round((pane.photo.naturalWidth || 1) * pane.photoScale);
    const stageH = pane.stage.clientHeight || Math.round((pane.photo.naturalHeight || 1) * pane.photoScale);
    this.setPaneScroll(
      pane,
      center[0] * stageW - pane.pane.clientWidth / 2,
      center[1] * stageH - pane.pane.clientHeight / 2,
      suppressSync,
    );
  }

  private paneBoardCenterNorm(pane: ViewPane): [number, number] | null {
    const bounds = this.renderOverlayPhotoBounds(pane.config);
    const width = pane.photo.naturalWidth;
    const height = pane.photo.naturalHeight;
    if (!bounds || !width || !height) return null;
    return [
      (bounds.x + bounds.w / 2) / width,
      (bounds.y + bounds.h / 2) / height,
    ];
  }

  private requestPanZoomSync(source: ViewPane) {
    if (this.syncingPanZoom || this.panes.length < 2) return;
    if (this.panSyncSource && source !== this.panSyncSource) return;
    this.pendingPanZoomSource = source;
    if (this.syncPanZoomRaf) return;
    this.syncPanZoomRaf = requestAnimationFrame(() => {
      this.syncPanZoomRaf = 0;
      const latestSource = this.pendingPanZoomSource;
      this.pendingPanZoomSource = null;
      if (latestSource) this.syncPanZoomFrom(latestSource);
    });
  }

  private syncPanZoomFrom(source: ViewPane) {
    if (this.syncingPanZoom || this.panes.length < 2) return;
    const sourceCenter = this.paneViewportCenterNorm(source);
    if (!sourceCenter) return;
    const sourceBoardCenter = this.paneBoardCenterNorm(source);

    this.syncingPanZoom = true;
    try {
      for (const pane of this.panes) {
        if (pane === source) continue;
        pane.zoom = source.zoom;
        this.applyWarp(pane, false);
        const targetBoardCenter = this.paneBoardCenterNorm(pane);
        const targetCenter: [number, number] = sourceBoardCenter && targetBoardCenter
          ? [
              targetBoardCenter[0] + (sourceCenter[0] - sourceBoardCenter[0]),
              targetBoardCenter[1] + (sourceCenter[1] - sourceBoardCenter[1]),
            ]
          : sourceCenter;
        this.centerPaneOnNormalizedPoint(pane, targetCenter, true);
        this.applyWarp(pane, false);
      }
    } finally {
      this.syncingPanZoom = false;
    }
    this.drawFocusOverlay();
  }

  private setPaneZoom(pane: ViewPane, value: number, anchor?: { clientX: number; clientY: number }, sync = true) {
    if (!pane.photo.naturalWidth) return;
    const oldScale = pane.photoScale || 1;
    const rect = pane.pane.getBoundingClientRect();
    const localX = (anchor?.clientX ?? (rect.left + pane.pane.clientWidth / 2)) - rect.left;
    const localY = (anchor?.clientY ?? (rect.top + pane.pane.clientHeight / 2)) - rect.top;
    const photoX = (pane.pane.scrollLeft + localX) / oldScale;
    const photoY = (pane.pane.scrollTop + localY) / oldScale;

    pane.zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, value));
    this.applyWarp(pane, false);

    this.setPaneScroll(pane, photoX * pane.photoScale - localX, photoY * pane.photoScale - localY, true);
    this.applyWarp(pane, false);
    if (sync) this.requestPanZoomSync(pane);
    else this.drawFocusOverlay();
  }

  resetOverlayZoom() {
    this.fitRenderOverlayBounds();
  }

  private renderOverlayPhotoBounds(config: RuntimeViewConfig): Rect | null {
    const r = config.render_bbox;
    const corners = [
      [r.x, r.y],
      [r.x + r.w, r.y],
      [r.x + r.w, r.y + r.h],
      [r.x, r.y + r.h],
    ].map(([x, y]) => project(config.H, x, y));
    const xs = corners.map((p) => p[0]);
    const ys = corners.map((p) => p[1]);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
  }

  fitRenderOverlayBounds() {
    for (const pane of this.panes) this.fitRenderOverlayBoundsForPane(pane);
    this.drawFocusOverlay();
  }

  private fitRenderOverlayBoundsForPane(pane: ViewPane) {
    if (!pane.photo.naturalWidth) return;
    const bounds = this.renderOverlayPhotoBounds(pane.config);
    if (!bounds?.w || !bounds?.h) return;

    const nw = pane.photo.naturalWidth;
    const nh = pane.photo.naturalHeight;
    const viewportW = Math.max(320, pane.pane.clientWidth || nw);
    const viewportH = Math.max(240, pane.pane.clientHeight || nh);
    const baseScale = Math.min(1, viewportW / nw, viewportH / nh);
    const margin = 0.86;
    const desiredPhotoScale = Math.min((viewportW * margin) / bounds.w, (viewportH * margin) / bounds.h);
    pane.zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, desiredPhotoScale / baseScale));
    this.applyWarp(pane);

    const centerX = (bounds.x + bounds.w / 2) * pane.photoScale;
    const centerY = (bounds.y + bounds.h / 2) * pane.photoScale;
    this.setPaneScroll(pane, centerX - viewportW / 2, centerY - viewportH / 2, true);
    this.applyWarp(pane);
  }

  private onWheel(e: WheelEvent, pane: ViewPane) {
    // Outer photo+overlay zoom. KiCanvas internal camera zoom stays frozen.
    if (!pane.photo.naturalWidth) return;
    e.preventDefault();
    const factor = Math.exp(-e.deltaY * 0.001);
    this.setPaneZoom(pane, pane.zoom * factor, { clientX: e.clientX, clientY: e.clientY });
  }

  private worldFromClient(clientX: number, clientY: number, pane: ViewPane): Vec2 | null {
    return pane.viewer.updateMouseFromClient(clientX, clientY);
  }

  private hasClickableUnder(clientX: number, clientY: number, pane: ViewPane): boolean {
    if (!pane.viewer?.layers) return false;
    const world = this.worldFromClient(clientX, clientY, pane);
    if (!world) return false;
    for (const _ of pane.viewer.layers.query_point(world)) {
      return true;
    }
    return false;
  }

  private onPanMouseDown(e: MouseEvent, pane: ViewPane) {
    if (e.button !== 0 || !pane.photo.naturalWidth) return;
    if (this.hasClickableUnder(e.clientX, e.clientY, pane)) return;
    if (this.panSyncReleaseRaf) cancelAnimationFrame(this.panSyncReleaseRaf);
    this.panSyncReleaseRaf = 0;
    this.panSyncSource = pane;
    this.pendingPanZoomSource = null;
    if (this.syncPanZoomRaf) cancelAnimationFrame(this.syncPanZoomRaf);
    this.syncPanZoomRaf = 0;
    this.activePan = { pane, lastX: e.clientX, lastY: e.clientY, moved: false };
  }

  private onPanMouseMove(e: MouseEvent) {
    if (!this.activePan) return;
    const state = this.activePan;
    const dx = e.clientX - state.lastX;
    const dy = e.clientY - state.lastY;
    if (Math.hypot(dx, dy) > 1) state.moved = true;
    this.setPaneScroll(state.pane, state.pane.pane.scrollLeft - dx, state.pane.pane.scrollTop - dy, true);
    state.lastX = e.clientX;
    state.lastY = e.clientY;
    this.applyWarp(state.pane, false);
    this.requestPanZoomSync(state.pane);
  }

  private onPanMouseUp() {
    this.suppressNextClick = !!this.activePan?.moved;
    this.activePan = null;
    // Keep the gesture source authoritative while delayed scroll events from
    // the synchronized pane drain. Otherwise a clamped target can feed its edge
    // position back and make the dragged pane jump.
    this.panSyncReleaseRaf = requestAnimationFrame(() => {
      this.panSyncReleaseRaf = requestAnimationFrame(() => {
        this.panSyncReleaseRaf = 0;
        this.panSyncSource = null;
      });
    });
  }

  private clearFocusAndSelection() {
    this.syncingSelection = true;
    try {
      for (const pane of this.panes) {
        pane.viewer.select(null);
        pane.viewer.clearNetHighlight(false);
      }
    } finally {
      this.syncingSelection = false;
    }
    this.selectedItem = null;
    this.highlightedNet = null;
    selectionEl.textContent = "";
    this.updateFocusAnimation();
  }

  private onPaneClick(e: MouseEvent, pane: ViewPane) {
    if (this.suppressNextClick) {
      this.suppressNextClick = false;
      return;
    }
    if (pane.viewer.pickAtClient(e.clientX, e.clientY)) return;
    this.clearFocusAndSelection();
  }

  private fitPhotoInViewer(pane: ViewPane): number {
    const nw = pane.photo.naturalWidth || 1;
    const nh = pane.photo.naturalHeight || 1;
    const availableW = Math.max(320, pane.pane.clientWidth || nw);
    const availableH = Math.max(240, pane.pane.clientHeight || nh);
    const baseScale = Math.min(1, availableW / nw, availableH / nh);
    const scale = baseScale * pane.zoom;
    const w = Math.round(nw * scale);
    const h = Math.round(nh * scale);

    pane.stage.style.width = `${w}px`;
    pane.stage.style.height = `${h}px`;
    pane.photo.style.width = `${w}px`;
    pane.photo.style.height = `${h}px`;
    return scale;
  }

  private applyWarp(pane?: ViewPane, redrawFocus = true) {
    const targets = pane ? [pane] : this.panes;
    for (const p of targets) {
      if (!p.photo.naturalWidth) continue;
      p.photoScale = this.fitPhotoInViewer(p);
      const transform = homographyToMatrix3d(p.config.H, 1, p.photoScale);
      p.canvas.style.opacity = String(p.opacity);
      p.canvas.style.transform = transform;
      p.viewer.screenTransform = clientTransformFor(p.stage, p.config.H, p.photoScale);
    }
    if (redrawFocus) this.drawFocusOverlay();
  }

  private syncFocusCanvasSize() {
    const rect = this.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    const rawDpr = window.devicePixelRatio || 1;
    const pixelCapScale = Math.sqrt(FOCUS_CANVAS_MAX_PIXELS / Math.max(1, w * h));
    const dpr = Math.max(0.5, Math.min(rawDpr, FOCUS_CANVAS_MAX_SIDE / w, FOCUS_CANVAS_MAX_SIDE / h, pixelCapScale));

    this.focusCanvas.style.left = `${Math.round(rect.left)}px`;
    this.focusCanvas.style.top = `${Math.round(rect.top)}px`;
    if (this.overlayControls) {
      this.overlayControls.style.left = `${Math.round(rect.left + 12)}px`;
      this.overlayControls.style.top = `${Math.round(rect.top + 12)}px`;
    }
    this.focusCanvas.style.width = `${w}px`;
    this.focusCanvas.style.height = `${h}px`;

    const bw = Math.max(1, Math.round(w * dpr));
    const bh = Math.max(1, Math.round(h * dpr));
    if (this.focusCanvas.width !== bw || this.focusCanvas.height !== bh) {
      this.focusCanvas.width = bw;
      this.focusCanvas.height = bh;
    }
    return { w, h, dpr };
  }

  private stageToViewportPoint(pane: ViewPane, p: [number, number]): [number, number] {
    const stageRect = pane.stage.getBoundingClientRect();
    const hostRect = this.getBoundingClientRect();
    return [stageRect.left - hostRect.left + p[0], stageRect.top - hostRect.top + p[1]];
  }

  private worldToViewportPoint(pane: ViewPane, v: Vec2): [number, number] | null {
    if (!pane.viewer?.viewport) return null;
    const local = pane.viewer.viewport.camera.world_to_screen(v);
    const [px, py] = project(pane.config.H, local.x, local.y);
    return this.stageToViewportPoint(pane, [px * pane.photoScale, py * pane.photoScale]);
  }

  private bboxQuadViewport(pane: ViewPane, bb: any, grow: number): [number, number][] | null {
    if (!bb || !pane.viewer?.viewport) return null;
    const x1 = bb.x - grow;
    const y1 = bb.y - grow;
    const x2 = bb.x + bb.w + grow;
    const y2 = bb.y + bb.h + grow;
    const world = [new Vec2(x1, y1), new Vec2(x2, y1), new Vec2(x2, y2), new Vec2(x1, y2)];
    const pts = world.map((p) => this.worldToViewportPoint(pane, p));
    return pts.every(Boolean) ? pts as [number, number][] : null;
  }

  private circlePolygonViewport(pane: ViewPane, center: Vec2, radius: number, segments = 28): [number, number][] | null {
    const pts: ([number, number] | null)[] = [];
    for (let i = 0; i < segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      pts.push(this.worldToViewportPoint(pane, new Vec2(center.x + Math.cos(a) * radius, center.y + Math.sin(a) * radius)));
    }
    return pts.every(Boolean) ? pts as [number, number][] : null;
  }

  private selectedItemSide(): BoardSide | null {
    const layer = this.selectedItem?.layer;
    if (typeof layer !== "string") return null;
    if (layer.startsWith("B.")) return "B";
    if (layer.startsWith("F.")) return "F";
    return null;
  }

  private selectedQuadCss(pane: ViewPane): [number, number][] | null {
    const selectedSide = this.selectedItemSide();
    if (selectedSide && pane.config.side !== selectedSide) return null;
    const bb = this.selectedItem?.bbox ?? (this.selectedItem ? pane.viewer.selected : null);
    if (!bb) return null;
    return this.bboxQuadViewport(pane, bb, Math.max(bb.w * 0.12, bb.h * 0.12, 0.25));
  }

  private netNumberForItem(item: any): number | null {
    if (!item || !("net" in item)) return null;
    return typeof item.net === "number" ? item.net : (item.net?.number ?? null);
  }

  private netFocusShapes(pane: ViewPane): NetFocusShape[] {
    if (this.highlightedNet == null || !pane.viewer?.layers) return [];
    const out: NetFocusShape[] = [];
    const seen = new Set<string>();
    for (const layer of pane.viewer.layers.in_display_order()) {
      if (!layer.visible || layer.name === ":Overlay") continue;
      for (const [item, bbox] of layer.bboxes) {
        if (this.netNumberForItem(item) !== this.highlightedNet || !bbox?.valid) continue;
        const key = `${item?.uuid ?? item?.tstamp ?? item?.number ?? item?.constructor?.name}:${bbox.x.toFixed(3)},${bbox.y.toFixed(3)},${bbox.w.toFixed(3)},${bbox.h.toFixed(3)}`;
        if (seen.has(key)) continue;
        seen.add(key);

        if (item?.start && item?.end) {
          const a = this.worldToViewportPoint(pane, item.start);
          const b = this.worldToViewportPoint(pane, item.end);
          if (a && b) out.push({ kind: "line", a, b });
          continue;
        }

        const cname = item?.constructor?.name;
        if (cname === "Via") {
          const center = item.at?.position as Vec2 | undefined;
          const outerRadius = Number.isFinite(item.size) ? item.size / 2 : Math.min(bbox.w, bbox.h) / 2;
          if (center && outerRadius > 0) {
            const outer = this.circlePolygonViewport(pane, center, outerRadius);
            const drillRadius = Number.isFinite(item.drill) && item.drill > 0 ? item.drill / 2 : 0;
            const inner = drillRadius > 0 ? this.circlePolygonViewport(pane, center, drillRadius, 20) : null;
            if (outer) out.push({ kind: "via", outer, ...(inner ? { inner } : {}) });
          }
          continue;
        }

        if (cname === "Pad") {
          const grow = Math.max(Math.min(bbox.w, bbox.h) * 0.12, 0.035);
          const points = this.bboxQuadViewport(pane, bbox, grow);
          if (points) out.push({ kind: "quad", points });
        }
      }
    }
    return out;
  }

  private updateFocusAnimation() {
    // Static focus overlay. Continuous canvas pulse looked nice but made the
    // full-photo overlay noticeably janky on large/DPR displays.
    if (this.focusRaf) cancelAnimationFrame(this.focusRaf);
    this.focusRaf = 0;
    this.drawFocusOverlay();
  }

  private drawFocusOverlay() {
    if (!this.focusCanvas || !this.panes.length) return;
    const { dpr } = this.syncFocusCanvasSize();
    const ctx = this.focusCanvas.getContext("2d")!;
    const w = this.focusCanvas.width / dpr;
    const h = this.focusCanvas.height / dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const componentFocuses = this.selectedItem
      ? this.panes
        .map((pane) => ({ pane, quad: this.selectedQuadCss(pane) }))
        .filter((focus): focus is { pane: ViewPane; quad: [number, number][] } => Boolean(focus.quad))
      : [];
    const quads = componentFocuses.map((focus) => focus.quad);
    const netShapes = quads.length ? [] : this.panes.flatMap((pane) => this.netFocusShapes(pane));
    if (!quads.length && !netShapes.length) return;

    const pulse = 0.92;

    ctx.save();
    ctx.fillStyle = quads.length ? "rgba(0, 0, 0, 0.36)" : "rgba(0, 0, 0, 0.18)";
    if (quads.length) {
      const hostRect = this.getBoundingClientRect();
      for (const { pane } of componentFocuses) {
        const paneRect = pane.pane.getBoundingClientRect();
        ctx.fillRect(paneRect.left - hostRect.left, paneRect.top - hostRect.top, paneRect.width, paneRect.height);
      }
    } else {
      ctx.fillRect(0, 0, w, h);
    }
    if (quads.length) {
      ctx.globalCompositeOperation = "destination-out";
      for (const quad of quads) {
        ctx.beginPath();
        quad.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
        ctx.closePath();
        ctx.fillStyle = "rgba(0,0,0,1)";
        ctx.fill();
      }
    }
    ctx.restore();

    const drawPath = (points: [number, number][]) => {
      points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.closePath();
    };

    if (!quads.length) {
      const strokeNet = (stroke: string, lineWidth: number, padWidth: number) => {
        ctx.save();
        ctx.strokeStyle = stroke;
        ctx.fillStyle = stroke;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        for (const shape of netShapes) {
          ctx.beginPath();
          if (shape.kind === "line") {
            ctx.lineWidth = lineWidth;
            ctx.moveTo(shape.a[0], shape.a[1]);
            ctx.lineTo(shape.b[0], shape.b[1]);
            ctx.stroke();
          } else if (shape.kind === "via") {
            ctx.lineWidth = padWidth;
            drawPath(shape.outer);
            ctx.fill();
            ctx.stroke();
            if (shape.inner) {
              ctx.save();
              ctx.globalCompositeOperation = "destination-out";
              ctx.beginPath();
              drawPath(shape.inner);
              ctx.fill();
              ctx.restore();
            }
          } else {
            ctx.lineWidth = padWidth;
            drawPath(shape.points);
            ctx.stroke();
          }
        }
        ctx.restore();
      };
      strokeNet(`rgba(0, 0, 0, ${0.62 * pulse})`, 10, 6);
      strokeNet(`rgba(232, 177, 73, ${pulse})`, 4.2, 3);
      return;
    }

    const drawBracketsForQuad = (quad: [number, number][], stroke: string, width: number) => {
      const cx = quad.reduce((s, p) => s + p[0], 0) / quad.length;
      const cy = quad.reduce((s, p) => s + p[1], 0) / quad.length;
      const expanded = quad.map(([x, y]) => {
        const dx = x - cx;
        const dy = y - cy;
        const len = Math.hypot(dx, dy) || 1;
        return [x + (dx / len) * 7, y + (dy / len) * 7] as [number, number];
      });

      ctx.save();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      for (let i = 0; i < 4; i++) {
        const p = expanded[i];
        const prev = expanded[(i + 3) % 4];
        const next = expanded[(i + 1) % 4];
        const vPrev = [prev[0] - p[0], prev[1] - p[1]];
        const vNext = [next[0] - p[0], next[1] - p[1]];
        const lPrev = Math.hypot(vPrev[0], vPrev[1]) || 1;
        const lNext = Math.hypot(vNext[0], vNext[1]) || 1;
        const tick = Math.max(14, Math.min(34, Math.min(lPrev, lNext) * 0.24));
        ctx.moveTo(p[0], p[1]);
        ctx.lineTo(p[0] + (vPrev[0] / lPrev) * tick, p[1] + (vPrev[1] / lPrev) * tick);
        ctx.moveTo(p[0], p[1]);
        ctx.lineTo(p[0] + (vNext[0] / lNext) * tick, p[1] + (vNext[1] / lNext) * tick);
      }
      ctx.stroke();
      ctx.restore();
    };

    for (const quad of quads) {
      drawBracketsForQuad(quad, `rgba(0, 0, 0, ${0.72 * pulse})`, 10);
      drawBracketsForQuad(quad, `rgba(232, 177, 73, ${pulse})`, 4.4);
    }
  }

}

class WarpedBoardAppElement extends KCBoardAppElement {
  private activeLoadSrc: ProjectPage | null = null;
  private activeLoadPromise: Promise<void> | null = null;

  protected override make_viewer_element(): WarpedBoardViewerElement {
    return html`<warped-board-viewer></warped-board-viewer>` as WarpedBoardViewerElement;
  }

  override renderedCallback(): void | undefined {
    super.renderedCallback();
    requestAnimationFrame(() => this.removeNoopToolbarButtons());
  }

  private removeNoopToolbarButtons(attempt = 0) {
    // KiCanvas's built-in zoom buttons mutate the internal board camera. In this
    // photo-registered mode the camera must stay frozen, so the buttons appear
    // to do nothing useful. Keep the sidebar/panels but remove those controls.
    const bottom = this.renderRoot.querySelector("kc-viewer-bottom-toolbar") as HTMLElement | null;
    const root = bottom?.shadowRoot;
    const buttons = root?.querySelectorAll('kc-ui-button[slot="right"]');
    buttons?.forEach((el) => el.remove());
    if ((!root || !buttons?.length) && attempt < 20) {
      window.setTimeout(() => this.removeNoopToolbarButtons(attempt + 1), 100);
    }
  }

  override async load(src: ProjectPage) {
    if (this.activeLoadSrc === src && this.activeLoadPromise) {
      return this.activeLoadPromise;
    }
    // KCViewerAppElement hides itself until load finishes. Our viewer needs a
    // non-zero layout box before KiCanvas's viewport.ready can resolve, so make
    // the app visible while the warped viewer initializes.
    this.hidden = false;
    // In this custom wrapper the project can finish loading before the base app
    // has resolved viewerReady. The viewer element is already rendered here, so
    // unblock the base load path explicitly.
    if (!this.viewerReady.resolved) this.viewerReady.resolve(true);
    const promise = super.load(src).finally(() => {
      if (this.activeLoadPromise === promise) {
        this.activeLoadPromise = null;
        this.activeLoadSrc = null;
      }
    });
    this.activeLoadSrc = src;
    this.activeLoadPromise = promise;
    return promise;
  }
}

class WarpedKiCanvasOverlayElement extends KCUIElement {
  static override styles = [
    ...KCUIElement.styles,
    new CSS(kcUiStyles),
    css`
      :host {
        display: block;
        width: 100%;
        height: 100vh;
        min-height: 0;
        color: var(--fg);
        background: var(--bg);
        font-family: system-ui, -apple-system, "Segoe UI", sans-serif;

        --bg: #111214;
        --fg: #ecefed;
        --tooltip-bg: #2a2d2f;
        --tooltip-fg: #ecefed;
        --tooltip-border: 1px solid #4a5055;

        --scrollbar-bg: #151719;
        --scrollbar-fg: #4a5055;
        --scrollbar-hover-bg: #303438;
        --scrollbar-hover-fg: #646b70;
        --scrollbar-active-bg: #303438;
        --scrollbar-active-fg: #d3a348;

        --activity-bar-bg: #181a1c;
        --activity-bar-fg: #a5aaa7;
        --activity-bar-active-bg: #282b2e;
        --activity-bar-active-fg: #ecefed;

        --resizer-bg: #303438;
        --resizer-active-bg: #d3a348;

        --panel-bg: #151719;
        --panel-fg: #ecefed;
        --panel-border: 1px solid #303438;
        --panel-title-bg: #202326;
        --panel-title-fg: #ecefed;
        --panel-title-border: 1px solid #303438;
        --panel-title-button-bg: transparent;
        --panel-title-button-fg: #a5aaa7;
        --panel-title-button-hover-bg: #303438;
        --panel-title-button-hover-fg: #e4b65e;
        --panel-title-button-disabled-bg: transparent;
        --panel-title-button-disabled-fg: #666b6e;
        --panel-subtitle-bg: #1c1f21;
        --panel-subtitle-fg: #a5aaa7;

        --dropdown-bg: #25282b;
        --dropdown-fg: #ecefed;
        --dropdown-hover-bg: #303438;
        --dropdown-hover-fg: #ecefed;
        --dropdown-active-bg: #3a3426;
        --dropdown-active-fg: #f2dfb4;

        --button-bg: #2a2d2f;
        --button-fg: #ecefed;
        --button-hover-bg: #363a3d;
        --button-hover-fg: #ecefed;
        --button-focus-outline: 1px solid #d3a348;
        --button-selected-bg: #d3a348;
        --button-selected-fg: #111214;
        --button-disabled-bg: #181a1c;
        --button-disabled-fg: #666b6e;
        --button-success-bg: #31362f;
        --button-success-fg: #dce2d6;
        --button-success-hover-bg: #41483d;
        --button-success-hover-fg: #f0f3ed;
        --button-danger-bg: #3b2929;
        --button-danger-fg: #e5b4af;
        --button-danger-hover-bg: #d5736b;
        --button-danger-hover-fg: #111214;
        --button-outline-bg: #202326;
        --button-outline-fg: #ecefed;
        --button-outline-hover-bg: #303438;
        --button-outline-hover-fg: #e4b65e;
        --button-outline-disabled-bg: #181a1c;
        --button-outline-disabled-fg: #666b6e;
        --button-toolbar-bg: #181a1c;
        --button-toolbar-fg: #ecefed;
        --button-toolbar-hover-bg: #303438;
        --button-toolbar-hover-fg: #e4b65e;
        --button-toolbar-disabled-bg: #181a1c;
        --button-toolbar-disabled-fg: #666b6e;
        --button-toolbar-alt-bg: #25282b;
        --button-toolbar-alt-hover-bg: #363a3d;
        --button-toolbar-alt-hover-fg: #e4b65e;
        --button-toolbar-alt-disabled-bg: #181a1c;
        --button-menu-bg: transparent;
        --button-menu-fg: #ecefed;
        --button-menu-hover-bg: transparent;
        --button-menu-hover-fg: #e4b65e;
        --button-menu-disabled-bg: transparent;
        --button-menu-disabled-fg: #666b6e;

        --input-bg: #111214;
        --input-fg: #ecefed;
        --input-border: 1px solid #4a5055;
        --input-accent: #d3a348;
        --input-hover-shadow: none;
        --input-focus-outline: 1px solid #d3a348;
        --input-placeholder: #8c918e;
        --input-disabled-bg: #181a1c;
        --input-disabled-fg: #666b6e;
        --input-range-bg: #4a5055;
        --input-range-fg: #d3a348;
        --input-range-hover-bg: #e4b65e;
        --input-range-disabled-bg: #303438;
        --input-range-hover-shadow: none;
        --input-range-handle-shadow: none;

        --list-item-bg: #151719;
        --list-item-fg: #ecefed;
        --list-item-active-bg: #3a3426;
        --list-item-active-fg: #f2dfb4;
        --list-item-hover-bg: #282b2e;
        --list-item-hover-fg: #ecefed;
        --list-item-disabled-bg: #151719;
        --list-item-disabled-fg: #666b6e;
        --grid-outline: #303438;

        --focus-overlay-bg: #d3a348;
        --focus-overlay-opacity: 0.28;
        --focus-overlay-fg: #111214;
      }
      warped-board-app {
        display: block;
        width: 100%;
        height: 100%;
      }
    `,
  ];

  startupSource: StartupSource = { kind: "example" };
  abortSignal: AbortSignal = new AbortController().signal;
  private project = new Project();
  private photoObjectUrls: string[] = [];

  constructor() {
    super();
    provideContext(this, "project", this.project);
  }

  private get warpedViewerElement(): WarpedBoardViewerElement | null {
    return this.renderRoot
      .querySelector("warped-board-app")
      ?.shadowRoot?.querySelector("warped-board-viewer") as WarpedBoardViewerElement | null;
  }

  setOverlayOpacity(value: number) {
    this.warpedViewerElement?.setOverlayOpacity(value);
  }

  setOverlayZoom(value: number) {
    this.warpedViewerElement?.setOverlayZoom(value);
  }

  resetOverlayZoom() {
    this.warpedViewerElement?.resetOverlayZoom();
  }

  fitRenderOverlayBounds() {
    this.warpedViewerElement?.fitRenderOverlayBounds();
  }

  override render() {
    return html`<warped-board-app controls="full" controlslist="nodownload noflipview nofullscreen"></warped-board-app>`;
  }

  override initialContentCallback() {
    void this.loadProject();
  }

  override disconnectedCallback() {
    for (const url of this.photoObjectUrls) URL.revokeObjectURL(url);
    this.photoObjectUrls = [];
    super.disconnectedCallback();
  }

  private throwIfCancelled() {
    if (this.abortSignal.aborted) throw new DOMException("Registration cancelled", "AbortError");
  }

  private async loadProject() {
    try {
      this.throwIfCancelled();
      let boardText: string;
      let boardName: string;

      if (this.startupSource.kind === "upload") {
        setStatus("reading uploaded board…");
        boardText = sanitizeBoardText(await this.startupSource.board.text());
        this.throwIfCancelled();
        boardName = this.startupSource.board.name.replace(/\s+/g, "_") || "board.kicad_pcb";
        this.photoObjectUrls = this.startupSource.photos.map(({ file }) => URL.createObjectURL(file));
        runtimeConfig = {
          board: boardName,
          browserRegistration: true,
          views: this.startupSource.photos.map((photo, index) => ({
            id: photo.side === "F" ? "front" : "back",
            label: photo.label,
            side: photo.side,
            photo: this.photoObjectUrls[index],
            H: [1, 0, 0, 0, 1, 0, 0, 0, 1],
            render_bbox: { x: 0, y: 0, w: RENDER_SIZE, h: RENDER_SIZE },
          })),
        };
      } else {
        setStatus("loading example config…");
        const rawConfig = await (await fetch("./config.json", { signal: this.abortSignal, cache: "no-store" })).json() as RawConfig;
        runtimeConfig = normalizeConfig(rawConfig);

        setStatus("loading example board…");
        const boardResponse = await fetch(runtimeConfig.board, { signal: this.abortSignal });
        if (!boardResponse.ok) throw new Error(`fetch board: ${boardResponse.status}`);
        setStatus("reading board…");
        boardText = sanitizeBoardText(await boardResponse.text());
        boardName = basenameFromUrl(runtimeConfig.board).replace(/\s+/g, "_") || "board.kicad_pcb";
      }

      const boardFile = new File([boardText], boardName, { type: "text/plain" });
      setStatus("parsing board…");
      await this.project.load(new LocalFileSystem([boardFile]));
      this.throwIfCancelled();

      const registrationMode = new URLSearchParams(location.search).get("registration");
      const shouldRegisterInBrowser = registrationMode === "browser" || runtimeConfig.browserRegistration;
      if (shouldRegisterInBrowser) {
        runtimeConfig.views = await registerExampleInBrowser(
          this.project.first_page!.document as KicadPCB,
          runtimeConfig.views,
          setStatus,
          this.abortSignal,
        ) as RuntimeViewConfig[];
      }

      this.project.set_active_page(this.project.first_page!);

      // The built-in app can miss the project change if the page is activated
      // before its listener is registered. Force one load; WarpedBoardAppElement
      // dedupes this against any concurrent built-in load.
      await new Promise(requestAnimationFrame);
      this.throwIfCancelled();
      const app = this.renderRoot.querySelector("warped-board-app") as WarpedBoardAppElement | null;
      if (app && this.project.active_page) {
        void app.load(this.project.active_page);
      }

      setStatus("loading KiCanvas viewer…");
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      console.error("[kistone] loadProject failed", error);
      setStatus(`error: ${friendlyError(error)}`);
    }
  }
}

customElements.define("warped-board-viewer", WarpedBoardViewerElement);
customElements.define("warped-board-app", WarpedBoardAppElement);
customElements.define("warped-kicanvas-overlay", WarpedKiCanvasOverlayElement);

const appEl = document.getElementById("app")!;
const boardDropEl = document.getElementById("boardDrop") as HTMLElement;
const frontDropEl = document.getElementById("frontDrop") as HTMLElement;
const backDropEl = document.getElementById("backDrop") as HTMLElement;
const boardBrowseEl = document.getElementById("boardBrowse") as HTMLButtonElement;
const frontBrowseEl = document.getElementById("frontBrowse") as HTMLButtonElement;
const backBrowseEl = document.getElementById("backBrowse") as HTMLButtonElement;
const boardPickerEl = document.getElementById("boardPicker") as HTMLInputElement;
const photoPickerEl = document.getElementById("photoPicker") as HTMLInputElement;
const buildOverlayEl = document.getElementById("buildOverlay") as HTMLButtonElement;
const boardFileChipEl = document.getElementById("boardFileChip")!;
const frontFileNameEl = document.getElementById("frontFileName")!;
const backFileNameEl = document.getElementById("backFileName")!;
const frontPreviewEl = document.getElementById("frontPreview") as HTMLImageElement;
const backPreviewEl = document.getElementById("backPreview") as HTMLImageElement;

const uploadSelection: { board: File | null; F: File | null; B: File | null } = {
  board: null,
  F: null,
  B: null,
};
const previewUrls: Partial<Record<BoardSide, string>> = {};
let photoPickerSide: BoardSide = "F";

function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function isBoardFile(file: File): boolean {
  return file.name.toLowerCase().endsWith(".kicad_pcb");
}

function isImageFile(file: File): boolean {
  return file.type.startsWith("image/") || /\.(?:jpe?g|png|webp|heic|heif)$/i.test(file.name);
}

function setBoardFile(file: File) {
  uploadSelection.board = file;
  boardDropEl.classList.add("has-file");
  boardFileChipEl.textContent = `${file.name} · ${formatFileSize(file.size)}`;
  updateBuildButton();
}

function setPhotoFile(side: BoardSide, file: File) {
  uploadSelection[side] = file;
  const drop = side === "F" ? frontDropEl : backDropEl;
  const name = side === "F" ? frontFileNameEl : backFileNameEl;
  const preview = side === "F" ? frontPreviewEl : backPreviewEl;
  if (previewUrls[side]) URL.revokeObjectURL(previewUrls[side]);
  previewUrls[side] = URL.createObjectURL(file);
  preview.src = previewUrls[side]!;
  preview.hidden = false;
  name.textContent = `${file.name} · ${formatFileSize(file.size)}`;
  drop.classList.add("has-file");
  updateBuildButton();
}

function removeFile(target: "board" | BoardSide) {
  if (target === "board") {
    uploadSelection.board = null;
    boardDropEl.classList.remove("has-file");
    boardFileChipEl.textContent = "";
  } else {
    uploadSelection[target] = null;
    const drop = target === "F" ? frontDropEl : backDropEl;
    const name = target === "F" ? frontFileNameEl : backFileNameEl;
    const preview = target === "F" ? frontPreviewEl : backPreviewEl;
    if (previewUrls[target]) URL.revokeObjectURL(previewUrls[target]);
    delete previewUrls[target];
    preview.src = EMPTY_PREVIEW_SRC;
    preview.hidden = true;
    name.textContent = "drop or browse";
    drop.classList.remove("has-file");
  }
  updateBuildButton();
}

function updateBuildButton() {
  buildOverlayEl.disabled = !(uploadSelection.board && (uploadSelection.F || uploadSelection.B));
}

function ingestFiles(files: File[], preferred?: "board" | BoardSide) {
  if (preferred === "board") {
    const board = files.find(isBoardFile);
    if (board) setBoardFile(board);
    return;
  }
  if (preferred === "F" || preferred === "B") {
    const photo = files.find(isImageFile);
    if (photo) setPhotoFile(preferred, photo);
    return;
  }

  const board = files.find(isBoardFile);
  if (board) setBoardFile(board);
  for (const photo of files.filter(isImageFile)) {
    if (!uploadSelection.F) setPhotoFile("F", photo);
    else if (!uploadSelection.B) setPhotoFile("B", photo);
  }
}

function installDropTarget(element: HTMLElement, target: "board" | BoardSide) {
  for (const type of ["dragenter", "dragover"]) {
    element.addEventListener(type, (event) => {
      event.preventDefault();
      event.stopPropagation();
      element.classList.add("is-over");
    });
  }
  element.addEventListener("dragleave", () => element.classList.remove("is-over"));
  element.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    element.classList.remove("is-over");
    ingestFiles(Array.from(event.dataTransfer?.files ?? []), target);
  });
}

installDropTarget(boardDropEl, "board");
installDropTarget(frontDropEl, "F");
installDropTarget(backDropEl, "B");

for (const button of document.querySelectorAll<HTMLButtonElement>(".file-remove")) {
  button.addEventListener("click", () => removeFile(button.dataset["remove"] as "board" | BoardSide));
}

boardBrowseEl.addEventListener("click", () => boardPickerEl.click());
frontBrowseEl.addEventListener("click", () => {
  photoPickerSide = "F";
  photoPickerEl.click();
});
backBrowseEl.addEventListener("click", () => {
  photoPickerSide = "B";
  photoPickerEl.click();
});
boardPickerEl.addEventListener("change", () => {
  const file = boardPickerEl.files?.[0];
  if (file) setBoardFile(file);
  boardPickerEl.value = "";
});
photoPickerEl.addEventListener("change", () => {
  const file = photoPickerEl.files?.[0];
  if (file) setPhotoFile(photoPickerSide, file);
  photoPickerEl.value = "";
});

launchEl.addEventListener("dragover", (event) => {
  event.preventDefault();
  launchEl.classList.add("is-dragging");
});
launchEl.addEventListener("dragleave", (event) => {
  if (event.relatedTarget && launchEl.contains(event.relatedTarget as Node)) return;
  launchEl.classList.remove("is-dragging");
});
launchEl.addEventListener("drop", (event) => {
  event.preventDefault();
  launchEl.classList.remove("is-dragging");
  ingestFiles(Array.from(event.dataTransfer?.files ?? []));
});

let activeRunController: AbortController | null = null;
let activeSource: StartupSource | null = null;

function clearExampleUrl() {
  const url = new URL(location.href);
  url.searchParams.delete("example");
  url.searchParams.delete("registration");
  history.replaceState(null, "", url);
}

function clearUploadSelection() {
  removeFile("board");
  removeFile("F");
  removeFile("B");
}

function returnToLaunch({ clearFiles = false }: { clearFiles?: boolean } = {}) {
  activeRunController?.abort();
  activeRunController = null;
  appEl.replaceChildren();
  progressEl.hidden = true;
  progressEl.classList.remove("is-error");
  newSessionEl.hidden = true;
  launchEl.hidden = false;
  if (clearFiles) clearUploadSelection();
  if (activeSource?.kind === "example") clearExampleUrl();
  activeSource = null;
  statusEl.textContent = "waiting for files";
  (clearFiles ? boardBrowseEl : buildOverlayEl).focus();
}

function begin(source: StartupSource) {
  activeRunController?.abort();
  activeRunController = new AbortController();
  activeSource = source;
  launchEl.hidden = true;
  newSessionEl.hidden = true;
  progressEl.hidden = false;
  progressEl.classList.remove("is-error");
  progressResetEl.hidden = true;
  progressCancelEl.hidden = false;
  progressStage = 1;
  progressFillEl.style.transform = `scaleX(${1 / TOTAL_PROGRESS_STAGES})`;
  progressPercentEl.textContent = `1 / ${TOTAL_PROGRESS_STAGES}`;
  progressTrackEl.setAttribute("aria-valuenow", "1");
  progressTitleEl.textContent = "registering / stage 1";
  progressMessageEl.textContent = "Preparing files…";
  statusEl.textContent = "Preparing files";

  const overlay = document.createElement("warped-kicanvas-overlay") as WarpedKiCanvasOverlayElement;
  overlay.startupSource = source;
  overlay.abortSignal = activeRunController.signal;
  appEl.replaceChildren(overlay);
}

buildOverlayEl.addEventListener("click", () => {
  if (!uploadSelection.board) return;
  const photos: Array<{ side: BoardSide; file: File; label: string }> = [];
  if (uploadSelection.F) photos.push({ side: "F", file: uploadSelection.F, label: "Front" });
  if (uploadSelection.B) photos.push({ side: "B", file: uploadSelection.B, label: "Back" });
  if (!photos.length) return;
  begin({ kind: "upload", board: uploadSelection.board, photos });
});
progressResetEl.addEventListener("click", () => {
  returnToLaunch({ clearFiles: activeSource?.kind !== "upload" });
});
progressCancelEl.addEventListener("click", () => {
  const preserveFiles = activeSource?.kind === "upload";
  returnToLaunch({ clearFiles: !preserveFiles });
});
newSessionEl.addEventListener("click", () => returnToLaunch({ clearFiles: true }));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !progressEl.hidden && !progressCancelEl.hidden) {
    progressCancelEl.click();
  }
});

if (new URLSearchParams(location.search).get("example") === "itsybitsy-rp2040") {
  begin({ kind: "example" });
}
