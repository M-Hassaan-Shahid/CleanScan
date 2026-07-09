/* CleanScan UI — capture, draggable corner adjust, pages, export. */

const $ = (id) => document.getElementById(id);

let sessionId = null;
let corners = null;        // [[x,y] x4] in source-image pixels
let imgSize = { w: 0, h: 0 };
let previewImg = new Image();
let filterName = "bw";
let dragging = -1;

async function ensureSession() {
  if (!sessionId) {
    const resp = await fetch("/api/session", { method: "POST" });
    sessionId = (await resp.json()).session_id;
  }
  return sessionId;
}

/* ---- capture ---- */
const drop = $("drop");
drop.addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", (e) => {
  if (e.target.files[0]) uploadPhoto(e.target.files[0]);
});
["dragover", "dragenter"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("dragover"); })
);
drop.addEventListener("drop", (e) => {
  if (e.dataTransfer.files[0]) uploadPhoto(e.dataTransfer.files[0]);
});

async function uploadPhoto(file) {
  const status = $("captureStatus");
  status.hidden = false;
  status.className = "status working";
  status.textContent = "Finding the document";

  const form = new FormData();
  form.append("file", file);
  try {
    const sid = await ensureSession();
    const resp = await fetch(`/api/session/${sid}/detect`, { method: "POST", body: form });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || "Could not read the photo.");
    status.hidden = true;

    corners = body.corners;
    imgSize = { w: body.width, h: body.height };
    previewImg = new Image();
    previewImg.onload = () => {
      $("capturePanel").hidden = true;
      $("adjustPanel").hidden = false;
      drawCanvas();
    };
    previewImg.src = `data:image/jpeg;base64,${body.preview_jpeg_base64}`;
  } catch (err) {
    status.className = "status error";
    status.textContent = err.message;
  } finally {
    $("fileInput").value = "";
  }
}

/* ---- corner adjustment canvas ---- */
const canvas = $("adjustCanvas");
const ctx = canvas.getContext("2d");

function canvasScale() {
  return canvas.width / imgSize.w;
}

function drawCanvas() {
  const maxW = canvas.parentElement.clientWidth - 4;
  const scale = Math.min(1, maxW / imgSize.w);
  canvas.width = imgSize.w * scale;
  canvas.height = imgSize.h * scale;

  ctx.drawImage(previewImg, 0, 0, canvas.width, canvas.height);
  const s = canvasScale();

  // dim outside the quad
  ctx.save();
  ctx.fillStyle = "rgba(0,0,0,.45)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.globalCompositeOperation = "destination-out";
  quadPath(s);
  ctx.fill();
  ctx.restore();

  ctx.strokeStyle = "#0e7a5f";
  ctx.lineWidth = 2.5;
  quadPath(s);
  ctx.stroke();

  corners.forEach(([x, y]) => {
    ctx.beginPath();
    ctx.arc(x * s, y * s, 9, 0, Math.PI * 2);
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.strokeStyle = "#0e7a5f";
    ctx.lineWidth = 3;
    ctx.stroke();
  });
}

function quadPath(s) {
  ctx.beginPath();
  ctx.moveTo(corners[0][0] * s, corners[0][1] * s);
  for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0] * s, corners[i][1] * s);
  ctx.closePath();
}

function pointerPos(e) {
  const rect = canvas.getBoundingClientRect();
  const s = canvasScale();
  return [
    ((e.clientX - rect.left) / rect.width) * canvas.width / s,
    ((e.clientY - rect.top) / rect.height) * canvas.height / s,
  ];
}

canvas.addEventListener("pointerdown", (e) => {
  const [x, y] = pointerPos(e);
  const grabRadius = 30 / canvasScale();
  dragging = corners.findIndex(
    ([cx, cy]) => Math.hypot(cx - x, cy - y) < grabRadius
  );
  if (dragging >= 0) canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  if (dragging < 0) return;
  const [x, y] = pointerPos(e);
  corners[dragging] = [
    Math.max(0, Math.min(imgSize.w - 1, x)),
    Math.max(0, Math.min(imgSize.h - 1, y)),
  ];
  drawCanvas();
});
canvas.addEventListener("pointerup", () => (dragging = -1));
window.addEventListener("resize", () => { if (!$("adjustPanel").hidden) drawCanvas(); });

/* ---- filters & add page ---- */
document.querySelectorAll(".filter-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    filterName = btn.dataset.f;
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  })
);

$("retakeBtn").addEventListener("click", () => {
  $("adjustPanel").hidden = true;
  $("capturePanel").hidden = false;
});

$("addPageBtn").addEventListener("click", async () => {
  const status = $("adjustStatus");
  status.hidden = false;
  status.className = "status working";
  status.textContent = "Processing page";
  try {
    const form = new FormData();
    form.append("corners", JSON.stringify(corners));
    form.append("filter_name", filterName);
    const resp = await fetch(`/api/session/${sessionId}/page`, { method: "POST", body: form });
    const body = await resp.json();
    if (!resp.ok) throw new Error(body.detail || "Processing failed.");
    status.hidden = true;

    const img = document.createElement("img");
    img.src = `data:image/jpeg;base64,${body.thumb_jpeg_base64}`;
    $("thumbs").appendChild(img);
    $("pageCount").textContent = `· ${body.page_count} page${body.page_count > 1 ? "s" : ""}`;

    $("adjustPanel").hidden = true;
    $("pagesPanel").hidden = false;
    $("hero").hidden = true;
  } catch (err) {
    status.className = "status error";
    status.textContent = err.message;
  }
});

$("morePagesBtn").addEventListener("click", () => {
  $("pagesPanel").hidden = true;
  $("capturePanel").hidden = false;
});

/* ---- export ---- */
$("exportBtn").addEventListener("click", async () => {
  const status = $("exportStatus");
  status.hidden = false;
  status.className = "status working";
  const ocr = $("ocrEnabled").checked;
  status.textContent = ocr
    ? "Running OCR and building your PDF — first run loads the models, hang tight"
    : "Building your PDF";
  $("exportBtn").disabled = true;

  try {
    const form = new FormData();
    form.append("ocr_enabled", ocr);
    form.append("language_set", $("languageSet").value);
    const resp = await fetch(`/api/session/${sessionId}/export`, { method: "POST", body: form });
    if (!resp.ok) {
      const body = await resp.json().catch(() => ({}));
      throw new Error(body.detail || "Export failed.");
    }
    const blob = await resp.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "cleanscan.pdf";
    a.click();
    URL.revokeObjectURL(a.href);
    status.hidden = true;
  } catch (err) {
    status.className = "status error";
    status.textContent = err.message;
  } finally {
    $("exportBtn").disabled = false;
  }
});
