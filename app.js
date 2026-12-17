// Cay thuoc VN (31 lop) classifier + THAT Grad-CAM, 100% on-device qua ONNX Runtime Web.
//
// Kien truc LHAN khong phai GAP+Linear don gian (khac bai cho/meo), ma la:
//   backbone EdgeNeXt -> local_feat (88ch,14x14, Stage3) + global_feat (168ch,7x7,
//   Stage4 sau Window-Attention) -> CrossScaleFusion (GAP tung nhanh, concat, gated
//   SE, Linear+GELU+LayerNorm) -> Linear head (31 lop).
//
// ONNX chi xuat logits + 2 feature map (local_feat, global_feat). Phan "head"
// (gate+proj+head, ~110K so) duoc load rieng (head_weights.bin) va forward+BACKWARD
// duoc lam bang tay (dao ham giai tich qua tung phep toan: Linear/ReLU/Sigmoid/
// GELU/LayerNorm) ngay trong JS -> cho Grad-CAM THAT (dung dao ham, khong xap xi),
// ma khong can autograd trong trinh duyet.

const MODEL_URL = "model/lhan_caythuoc.onnx";
const CONFIG_URL = "model/model_config.json";

ort.env.wasm.wasmPaths = new URL("lib/", document.baseURI).href;
ort.env.wasm.numThreads = 1; // khong gia dinh co COOP/COEP -> wasm don luong

const statusPill = document.getElementById("status-pill");
const resultSection = document.getElementById("result-section");
const loadingOverlay = document.getElementById("loading-overlay");
const predLabel = document.getElementById("pred-label");
const predConf = document.getElementById("pred-conf");
const top5Bars = document.getElementById("top5-bars");
const timingEl = document.getElementById("timing");
const canvasOriginal = document.getElementById("canvas-original");
const canvasHeatmap = document.getElementById("canvas-heatmap");
const canvasOverlay = document.getElementById("canvas-overlay");
const canvasLocal = document.getElementById("canvas-local");
const canvasGlobal = document.getElementById("canvas-global");
const workCanvas = document.getElementById("work-canvas");

const btnCamera = document.getElementById("btn-camera");
const btnGallery = document.getElementById("btn-gallery");
const btnAgain = document.getElementById("btn-again");
const btnSave = document.getElementById("btn-save");
const inputCamera = document.getElementById("input-camera");
const inputGallery = document.getElementById("input-gallery");
const langToggleBtn = document.getElementById("lang-toggle");

let session = null;
let config = null;
let W = null; // named Float32Array views into head_weights.bin

// ─── i18n: chi dich chu giao dien (nut, tieu de, huong dan...), KHONG dich
// ten cay / ten khoa hoc cua ket qua du doan (giu nguyen moi ngon ngu). ──────
const I18N = {
  vi: {
    title: "Cây thuốc Việt Nam",
    subtitle: "LHAN (EdgeNeXt + Attention) · chạy ngay trên máy · Grad-CAM",
    statusLoading: "Đang tải model…",
    statusReady: "Sẵn sàng · model đã tải xong",
    statusError: "Lỗi tải model",
    dropHint: "Chụp ảnh hoặc chọn ảnh lá / cây để nhận diện (31 loại cây thuốc)",
    guidelinesTitle: "Để nhận diện chính xác, chụp ảnh thế nào?",
    guidelinesList: [
      "Lấy nét rõ, không rung/mờ; đủ sáng, tránh chụp ngược sáng hoặc quá tối.",
      "Cây/lá cần nhận diện chiếm phần lớn khung hình và nằm ở giữa ảnh.",
      "Khung hình gần vuông: ứng dụng sẽ tự cắt phần giữa thành hình vuông, ảnh quá dài/hẹp có thể bị cắt mất phần quan trọng ở 2 bên hoặc trên dưới.",
      "Chỉ chụp 1 loại cây trong khung hình, tránh lẫn nhiều loại cây/lá khác.",
      "Nền đơn giản, tránh quá nhiều vật thể gây nhiễu phía sau.",
      "Chụp ảnh trực tiếp bằng camera, không chụp lại qua màn hình hoặc ảnh in.",
    ],
    btnCamera: "Chụp ảnh",
    btnGallery: "Chọn ảnh có sẵn",
    top5Title: "Top-5 dự đoán",
    gradcamTitle: "Grad-CAM (tổng hợp)",
    captionOriginal: "Ảnh gốc",
    captionGradcam: "Grad-CAM",
    captionOverlay: "Overlay",
    branchTitle: "Chi tiết 2 nhánh đặc trưng",
    branchHint: "Model kết hợp đặc trưng <b>cục bộ</b> (kết cấu lá/gân, Stage3) và <b>toàn cục</b> (hình dạng tổng thể, Stage4 + Attention). Grad-CAM tổng hợp ở trên là trung bình của 2 nhánh này.",
    captionLocal: "Cục bộ (lá/gân)",
    captionGlobal: "Toàn cục (hình dạng)",
    btnSave: "Lưu kết quả",
    btnAgain: "Ảnh khác",
    loadingText: "Đang phân tích…",
    footerText: "Model chạy hoàn toàn trên thiết bị (on-device, ONNX Runtime Web) · không gửi ảnh lên server",
    alertBadImage: "Không xử lý được ảnh này. Thử ảnh khác nhé.",
    timing: (ms) => `Suy luận trên thiết bị: ${ms} ms`,
    langToggleLabel: "EN",
  },
  en: {
    title: "Vietnamese Medicinal Plants",
    subtitle: "LHAN (EdgeNeXt + Attention) · runs on-device · Grad-CAM",
    statusLoading: "Loading model…",
    statusReady: "Ready · model loaded",
    statusError: "Failed to load model",
    dropHint: "Take or pick a photo of a leaf / plant to identify (31 species)",
    guidelinesTitle: "For accurate results, how should I take the photo?",
    guidelinesList: [
      "Keep it sharp (not blurry/shaky) and well lit — avoid backlighting or very dark shots.",
      "The leaf/plant should fill most of the frame and be centered.",
      "Keep the frame close to square: the app center-crops it to a square, so a very wide or tall photo may cut off important parts on the sides or top/bottom.",
      "Photograph only one plant species per frame — avoid mixing several plants/leaves.",
      "Use a plain background; avoid clutter behind the subject.",
      "Use a direct camera photo, not a photo of a screen or a printed picture.",
    ],
    btnCamera: "Take photo",
    btnGallery: "Choose photo",
    top5Title: "Top-5 predictions",
    gradcamTitle: "Grad-CAM (combined)",
    captionOriginal: "Original",
    captionGradcam: "Grad-CAM",
    captionOverlay: "Overlay",
    branchTitle: "Two feature branches, in detail",
    branchHint: "The model combines a <b>local</b> feature (leaf texture/veins, Stage3) with a <b>global</b> one (overall shape, Stage4 + Attention). The combined Grad-CAM above is the average of these two branches.",
    captionLocal: "Local (leaf/veins)",
    captionGlobal: "Global (shape)",
    btnSave: "Save result",
    btnAgain: "Another photo",
    loadingText: "Analyzing…",
    footerText: "Runs fully on-device (ONNX Runtime Web) · no image is sent to any server",
    alertBadImage: "Couldn't process this image. Please try another one.",
    timing: (ms) => `On-device inference: ${ms} ms`,
    langToggleLabel: "VI",
  },
};

const LANG_KEY = "caythuoc_lang";
let currentLang = localStorage.getItem(LANG_KEY) || "vi";
let currentStatusKey = "statusLoading";
let lastTimingMs = null;

function t(key) {
  return I18N[currentLang][key];
}

function applyLang(lang) {
  currentLang = lang;
  localStorage.setItem(LANG_KEY, lang);
  document.documentElement.lang = lang;

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.getAttribute("data-i18n"));
  });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => {
    el.innerHTML = t(el.getAttribute("data-i18n-html"));
  });
  document.querySelectorAll("[data-i18n-list]").forEach((el) => {
    const items = t(el.getAttribute("data-i18n-list")) || [];
    el.innerHTML = items.map((it) => `<li>${it}</li>`).join("");
  });
  langToggleBtn.textContent = t("langToggleLabel");

  // Cac phan render dong (khong phai static text trong HTML) can duoc ve lai
  // rieng theo ngon ngu hien tai:
  statusPill.textContent = t(currentStatusKey);
  if (lastTimingMs !== null) {
    timingEl.textContent = t("timing")(lastTimingMs);
  }
}

langToggleBtn.addEventListener("click", () => {
  applyLang(currentLang === "vi" ? "en" : "vi");
});

applyLang(currentLang);

function setStatus(key, state) {
  currentStatusKey = key;
  statusPill.textContent = t(key);
  statusPill.className = "status-pill" + (state ? " " + state : "");
}

async function init() {
  try {
    const cfgResp = await fetch(CONFIG_URL).then((r) => r.json());
    config = cfgResp;
    const [sess, weightsBuf] = await Promise.all([
      ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }),
      fetch("model/" + config.weights_bin).then((r) => r.arrayBuffer()),
    ]);
    session = sess;
    W = buildWeightViews(config.tensor_map, weightsBuf);
    setStatus("statusReady", "ready");
    btnCamera.disabled = false;
    btnGallery.disabled = false;
  } catch (err) {
    console.error(err);
    setStatus("statusError", "error");
  }
}

function buildWeightViews(tensorMap, buf) {
  const out = {};
  for (const [name, info] of Object.entries(tensorMap)) {
    const numel = info.shape.reduce((a, b) => a * b, 1);
    out[name] = new Float32Array(buf, info.offset, numel);
  }
  return out;
}

btnCamera.disabled = true;
btnGallery.disabled = true;
btnCamera.addEventListener("click", () => inputCamera.click());
btnGallery.addEventListener("click", () => inputGallery.click());
inputCamera.addEventListener("change", (e) => handleFile(e.target.files[0]));
inputGallery.addEventListener("change", (e) => handleFile(e.target.files[0]));
btnAgain.addEventListener("click", () => {
  resultSection.classList.add("hidden");
  inputCamera.value = "";
  inputGallery.value = "";
});
btnSave.addEventListener("click", saveResult);

async function handleFile(file) {
  if (!file || !session) return;
  loadingOverlay.classList.remove("hidden");
  try {
    const img = await loadImage(file);
    await runPipeline(img);
    resultSection.classList.remove("hidden");
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    console.error(err);
    alert(t("alertBadImage"));
  } finally {
    loadingOverlay.classList.add("hidden");
  }
}

function loadImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = reject;
    img.src = url;
  });
}

// ─── Linear algebra tho so cho phan "head" (gate+proj+head) ────────────────

function linearForward(Wm, b, x, outDim, inDim) {
  const y = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let s = b ? b[o] : 0;
    const base = o * inDim;
    for (let i = 0; i < inDim; i++) s += Wm[base + i] * x[i];
    y[o] = s;
  }
  return y;
}

// gx = W^T @ gy  (W co shape (outDim, inDim) kieu PyTorch Linear.weight)
function linearBackwardInput(Wm, gy, outDim, inDim) {
  const gx = new Float32Array(inDim);
  for (let o = 0; o < outDim; o++) {
    const g = gy[o];
    if (g === 0) continue;
    const base = o * inDim;
    for (let i = 0; i < inDim; i++) gx[i] += Wm[base + i] * g;
  }
  return gx;
}

function erf(x) {
  const sign = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741, a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
  const t = 1 / (1 + p * x);
  const y = 1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
  return sign * y;
}
const SQRT2 = Math.SQRT2;
const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);

function geluForward(x) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const phi = 0.5 * (1 + erf(x[i] / SQRT2));
    out[i] = x[i] * phi;
  }
  return out;
}
function geluGrad(xi) {
  const Phi = 0.5 * (1 + erf(xi / SQRT2));
  const phi = INV_SQRT_2PI * Math.exp(-0.5 * xi * xi);
  return Phi + xi * phi;
}

/**
 * Forward + backward qua gate+proj+head cho 1 vector v (256,) va 1 lop dich c.
 * Tra ve {logits(31), dLdv(256)} - dung cong thuc dao ham chuoi, khong autograd.
 */
function headForwardBackward(v, targetClass, eps) {
  const DIM = v.length; // 256
  const GATE_HIDDEN = (W.gate_0_bias.length); // 64

  // forward
  const z1 = linearForward(W.gate_0_weight, W.gate_0_bias, v, GATE_HIDDEN, DIM);
  const h1 = new Float32Array(GATE_HIDDEN);
  const reluMask = new Float32Array(GATE_HIDDEN);
  for (let i = 0; i < GATE_HIDDEN; i++) {
    h1[i] = z1[i] > 0 ? z1[i] : 0;
    reluMask[i] = z1[i] > 0 ? 1 : 0;
  }
  const z2 = linearForward(W.gate_2_weight, W.gate_2_bias, h1, DIM, GATE_HIDDEN);
  const s = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) s[i] = 1 / (1 + Math.exp(-z2[i]));

  const fusedV = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) fusedV[i] = v[i] * s[i];

  const p1 = linearForward(W.proj_0_weight, W.proj_0_bias, fusedV, DIM, DIM);
  const p2 = geluForward(p1);

  let mu = 0;
  for (let i = 0; i < DIM; i++) mu += p2[i];
  mu /= DIM;
  let variance = 0;
  for (let i = 0; i < DIM; i++) variance += (p2[i] - mu) * (p2[i] - mu);
  variance /= DIM;
  const sigma = Math.sqrt(variance + eps);
  const xhat = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) xhat[i] = (p2[i] - mu) / sigma;

  const p3 = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) p3[i] = xhat[i] * W.proj_2_weight[i] + W.proj_2_bias[i];

  const numClasses = W.head_bias.length;
  const logits = linearForward(W.head_weight, W.head_bias, p3, numClasses, DIM);

  // backward tu logit[targetClass]
  const gP3 = new Float32Array(DIM);
  const base = targetClass * DIM;
  for (let i = 0; i < DIM; i++) gP3[i] = W.head_weight[base + i];

  // LayerNorm backward
  const dLdxhat = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) dLdxhat[i] = gP3[i] * W.proj_2_weight[i];
  let meanA = 0, meanB = 0;
  for (let i = 0; i < DIM; i++) {
    meanA += dLdxhat[i];
    meanB += dLdxhat[i] * xhat[i];
  }
  meanA /= DIM;
  meanB /= DIM;
  const dLdp2 = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) dLdp2[i] = (dLdxhat[i] - meanA - xhat[i] * meanB) / sigma;

  // GELU backward
  const dLdp1 = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) dLdp1[i] = dLdp2[i] * geluGrad(p1[i]);

  // Linear backward (proj.0)
  const dLdfused = linearBackwardInput(W.proj_0_weight, dLdp1, DIM, DIM);

  // Gate elementwise: fusedV = v * s
  const gS = new Float32Array(DIM);
  const termA = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) {
    gS[i] = dLdfused[i] * v[i];
    termA[i] = dLdfused[i] * s[i];
  }

  // Sigmoid backward
  const dLdz2 = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) dLdz2[i] = gS[i] * s[i] * (1 - s[i]);

  // Linear backward (gate.2)
  const dLdh1 = linearBackwardInput(W.gate_2_weight, dLdz2, DIM, GATE_HIDDEN);

  // ReLU backward
  const dLdz1 = new Float32Array(GATE_HIDDEN);
  for (let i = 0; i < GATE_HIDDEN; i++) dLdz1[i] = dLdh1[i] * reluMask[i];

  // Linear backward (gate.0)
  const dLdvGate = linearBackwardInput(W.gate_0_weight, dLdz1, GATE_HIDDEN, DIM);

  const dLdv = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) dLdv[i] = termA[i] + dLdvGate[i];

  return { logits, dLdv };
}

// ─── Tien xu ly anh: resize canh ngan -> crop_size (giong timm eval transform) ──

function preprocessToWorkCanvas(img, size, resizeSize) {
  const iw = img.naturalWidth || img.width;
  const ih = img.naturalHeight || img.height;
  const scale = resizeSize / Math.min(iw, ih);
  const rw = Math.max(1, Math.round(iw * scale));
  const rh = Math.max(1, Math.round(ih * scale));

  const tmp = document.createElement("canvas");
  tmp.width = rw;
  tmp.height = rh;
  const tctx = tmp.getContext("2d");
  tctx.imageSmoothingEnabled = true;
  tctx.imageSmoothingQuality = "high";
  tctx.drawImage(img, 0, 0, rw, rh);

  const sx = Math.max(0, Math.floor((rw - size) / 2));
  const sy = Math.max(0, Math.floor((rh - size) / 2));

  workCanvas.width = size;
  workCanvas.height = size;
  const wctx = workCanvas.getContext("2d", { willReadFrequently: true });
  wctx.drawImage(tmp, sx, sy, size, size, 0, 0, size, size);
}

// ─── CAM: ReLU(sum_c grad[c] * feat[c,h,w]) cho 1 feature map bat ky ───────

function computeCAM(grad, feat, C, H, Wd) {
  const cam = new Float32Array(H * Wd);
  for (let pix = 0; pix < H * Wd; pix++) {
    let s = 0;
    for (let c = 0; c < C; c++) s += grad[c] * feat[c * H * Wd + pix];
    cam[pix] = Math.max(s, 0);
  }
  return cam;
}

function normalize01(arr) {
  let mn = Infinity, mx = -Infinity;
  for (const v of arr) {
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const range = mx - mn || 1e-8;
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = (arr[i] - mn) / range;
  return out;
}

// Upscale 1 ma tran H x Wd (gia tri 0..1) len size x size (grayscale 0..255), tra ve Uint8ClampedArray
function upscaleTo(norm01, H, Wd, size) {
  const tiny = document.createElement("canvas");
  tiny.width = Wd;
  tiny.height = H;
  const tctx = tiny.getContext("2d");
  const tinyImgData = tctx.createImageData(Wd, H);
  for (let i = 0; i < H * Wd; i++) {
    const v = Math.round(norm01[i] * 255);
    tinyImgData.data[i * 4] = v;
    tinyImgData.data[i * 4 + 1] = v;
    tinyImgData.data[i * 4 + 2] = v;
    tinyImgData.data[i * 4 + 3] = 255;
  }
  tctx.putImageData(tinyImgData, 0, 0);

  const upCanvas = document.createElement("canvas");
  upCanvas.width = size;
  upCanvas.height = size;
  const uctx = upCanvas.getContext("2d", { willReadFrequently: true });
  uctx.imageSmoothingEnabled = true;
  uctx.imageSmoothingQuality = "high";
  uctx.drawImage(tiny, 0, 0, Wd, H, 0, 0, size, size);
  return uctx.getImageData(0, 0, size, size).data; // RGBA, R=G=B=gray
}

function drawHeatmap(canvas, grayRGBA, size) {
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const t = grayRGBA[i * 4] / 255;
    const [r, g, b] = jetColor(t);
    imgData.data[i * 4] = r;
    imgData.data[i * 4 + 1] = g;
    imgData.data[i * 4 + 2] = b;
    imgData.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function drawOverlay(canvas, grayRGBA, originalRGBA, size) {
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(size, size);
  let overlayMax = 1e-8;
  const buf = new Float32Array(size * size * 3);
  for (let i = 0; i < size * size; i++) {
    const t = grayRGBA[i * 4] / 255;
    const [jr, jg, jb] = jetColor(t);
    const or_ = originalRGBA[i * 4] / 255;
    const og = originalRGBA[i * 4 + 1] / 255;
    const ob = originalRGBA[i * 4 + 2] / 255;
    const br = 0.5 * (jr / 255) + 0.5 * or_;
    const bg = 0.5 * (jg / 255) + 0.5 * og;
    const bb = 0.5 * (jb / 255) + 0.5 * ob;
    buf[i * 3] = br;
    buf[i * 3 + 1] = bg;
    buf[i * 3 + 2] = bb;
    if (br > overlayMax) overlayMax = br;
    if (bg > overlayMax) overlayMax = bg;
    if (bb > overlayMax) overlayMax = bb;
  }
  for (let i = 0; i < size * size; i++) {
    imgData.data[i * 4] = Math.min(255, Math.round((buf[i * 3] / overlayMax) * 255));
    imgData.data[i * 4 + 1] = Math.min(255, Math.round((buf[i * 3 + 1] / overlayMax) * 255));
    imgData.data[i * 4 + 2] = Math.min(255, Math.round((buf[i * 3 + 2] / overlayMax) * 255));
    imgData.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function jetColor(t) {
  const r = clamp01(1.5 - Math.abs(4 * t - 3)) * 255;
  const g = clamp01(1.5 - Math.abs(4 * t - 2)) * 255;
  const b = clamp01(1.5 - Math.abs(4 * t - 1)) * 255;
  return [r, g, b];
}
function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

// ─── Pipeline chinh ─────────────────────────────────────────────────────────

async function runPipeline(img) {
  const t0 = performance.now();
  const size = config.image_size;
  const resizeSize = Math.round(size / config.crop_pct);
  const mean = config.mean;
  const std = config.std;
  const classNames = config.class_names;
  const eps = config.layer_norm_eps;

  preprocessToWorkCanvas(img, size, resizeSize);
  const wctx = workCanvas.getContext("2d", { willReadFrequently: true });
  const rgba = wctx.getImageData(0, 0, size, size).data;

  const chw = new Float32Array(3 * size * size);
  const plane = size * size;
  for (let i = 0; i < plane; i++) {
    const r = rgba[i * 4] / 255;
    const g = rgba[i * 4 + 1] / 255;
    const b = rgba[i * 4 + 2] / 255;
    chw[i] = (r - mean[0]) / std[0];
    chw[plane + i] = (g - mean[1]) / std[1];
    chw[2 * plane + i] = (b - mean[2]) / std[2];
  }

  const tensor = new ort.Tensor("float32", chw, [1, 3, size, size]);
  const outputs = await session.run({ input: tensor });
  const logits = outputs.logits.data;
  const localFeat = outputs.local_feat.data;   // (1,88,14,14)
  const globalFeat = outputs.global_feat.data; // (1,168,7,7)
  const [, Clocal, Hlocal, Wlocal] = outputs.local_feat.dims;
  const [, Cglobal, Hglobal, Wglobal] = outputs.global_feat.dims;

  // Softmax
  const maxLogit = Math.max(...logits);
  const exps = Array.from(logits, (v) => Math.exp(v - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((v) => v / sumExp);
  const predIdx = probs.indexOf(Math.max(...probs));
  const predClass = classNames[predIdx];
  const confidence = probs[predIdx];

  // Pooled vectors (GAP tung nhanh, giong CrossScaleFusion.forward)
  const lv = new Float32Array(Clocal);
  for (let c = 0; c < Clocal; c++) {
    let s = 0;
    const base = c * Hlocal * Wlocal;
    for (let p = 0; p < Hlocal * Wlocal; p++) s += localFeat[base + p];
    lv[c] = s / (Hlocal * Wlocal);
  }
  const gv = new Float32Array(Cglobal);
  for (let c = 0; c < Cglobal; c++) {
    let s = 0;
    const base = c * Hglobal * Wglobal;
    for (let p = 0; p < Hglobal * Wglobal; p++) s += globalFeat[base + p];
    gv[c] = s / (Hglobal * Wglobal);
  }
  const v = new Float32Array(Clocal + Cglobal);
  v.set(lv, 0);
  v.set(gv, Clocal);

  // Forward+backward qua gate+proj+head (dao ham tay) cho lop du doan
  const { dLdv } = headForwardBackward(v, predIdx, eps);
  const dLdlv = dLdv.subarray(0, Clocal);
  const dLdgv = dLdv.subarray(Clocal, Clocal + Cglobal);

  // Grad-CAM tung nhanh
  const camLocalSmall = normalize01(computeCAM(dLdlv, localFeat, Clocal, Hlocal, Wlocal));
  const camGlobalSmall = normalize01(computeCAM(dLdgv, globalFeat, Cglobal, Hglobal, Wglobal));

  const localUp = upscaleTo(camLocalSmall, Hlocal, Wlocal, size);
  const globalUp = upscaleTo(camGlobalSmall, Hglobal, Wglobal, size);

  // CAM tong hop = trung binh 2 nhanh (sau khi upsample + chuan hoa RIENG tung nhanh).
  // KHONG chuan hoa lan 2 o day: moi nhanh da duoc chuan hoa ve [0,1] truoc do, neu
  // chuan hoa them lan nua se "keo cang" lai diem sang nhat thanh do/cam ngay ca khi
  // 2 nhanh khong cung dong y o cung 1 vi tri, lam vung "nong" tren overlay trong nho
  // hon muc do tin cay thuc te cua model. Giu nguyen thang [0,1] sau khi trung binh.
  const combined = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) {
    combined[i] = 0.5 * (localUp[i * 4] / 255) + 0.5 * (globalUp[i * 4] / 255);
  }
  const combinedRGBA = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const v8 = Math.round(combined[i] * 255);
    combinedRGBA[i * 4] = v8;
    combinedRGBA[i * 4 + 1] = v8;
    combinedRGBA[i * 4 + 2] = v8;
    combinedRGBA[i * 4 + 3] = 255;
  }

  canvasOriginal.width = size;
  canvasOriginal.height = size;
  canvasOriginal.getContext("2d").drawImage(workCanvas, 0, 0);

  drawHeatmap(canvasHeatmap, combinedRGBA, size);
  drawOverlay(canvasOverlay, combinedRGBA, rgba, size);
  drawHeatmap(canvasLocal, localUp, size);
  drawHeatmap(canvasGlobal, globalUp, size);

  // Text ket qua
  predLabel.textContent = predClass;
  predConf.textContent = (confidence * 100).toFixed(1) + "%";
  predConf.className = "conf-badge " + (confidence >= 0.7 ? "green" : confidence >= 0.4 ? "orange" : "red");

  // Top-5
  const ranked = probs
    .map((p, i) => ({ p, i }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 5);
  top5Bars.innerHTML = "";
  ranked.forEach((item, rank) => {
    const row = document.createElement("div");
    row.className = "prob-row" + (rank === 0 ? " top1" : "");
    const pct = (item.p * 100).toFixed(1);
    row.innerHTML = `
      <span class="rank">${rank + 1}</span>
      <span class="name" title="${classNames[item.i]}">${classNames[item.i]}</span>
      <span class="prob-track"><span class="prob-fill" style="width:${pct}%"></span></span>
      <span class="prob-pct">${pct}%</span>
    `;
    top5Bars.appendChild(row);
  });

  const t1 = performance.now();
  lastTimingMs = (t1 - t0).toFixed(0);
  timingEl.textContent = t("timing")(lastTimingMs);
}

function saveResult() {
  const stacked = document.createElement("canvas");
  const size = canvasOverlay.width;
  stacked.width = size * 3 + 20;
  stacked.height = size;
  const ctx = stacked.getContext("2d");
  ctx.fillStyle = "#0d1716";
  ctx.fillRect(0, 0, stacked.width, stacked.height);
  ctx.drawImage(canvasOriginal, 0, 0);
  ctx.drawImage(canvasHeatmap, size + 10, 0);
  ctx.drawImage(canvasOverlay, size * 2 + 20, 0);
  stacked.toBlob((blob) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const label = (predLabel.textContent || "ketqua").replace(/[^\p{L}\p{N}]+/gu, "_");
    a.download = `gradcam_${label}_${Date.now()}.png`;
    a.click();
    URL.revokeObjectURL(url);
  }, "image/png");
}

const ENABLE_SERVICE_WORKER = true;
if (ENABLE_SERVICE_WORKER && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("sw.js").catch((e) => console.warn("SW failed", e));
  });
}

init();
