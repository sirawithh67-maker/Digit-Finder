'use strict';

const fileInput = document.querySelector('#file');
const fileLimit = document.querySelector('#file-limit');
const dropzone = document.querySelector('#drop');
const sampleButtons = [...document.querySelectorAll('.sample')];
const confidence = document.querySelector('#confidence');
const confidenceValue = document.querySelector('#confidence-value');
const predictButton = document.querySelector('#predict');
const canvas = document.querySelector('#canvas');
const context = canvas.getContext('2d');
const filename = document.querySelector('#filename');
const placeholder = document.querySelector('#placeholder');
const status = document.querySelector('#status');
const detections = document.querySelector('#detections');
const count = document.querySelector('#count');
const emptyResult = document.querySelector('#empty-result');
const colors = ['#37e1b3', '#a88bf4', '#ffc66a', '#75b2ff', '#ff91b6', '#a2e25e', '#68deef', '#fc9a68', '#e7e877', '#de9cec'];
let selectedFile = null;
let image = null;
let busy = false;
let maxUploadMB = 4;

function setStatus(message, isError = false) {
  status.textContent = message;
  status.parentElement.classList.toggle('error', isError);
}

function setBusy(value) {
  busy = value;
  dropzone.disabled = value;
  confidence.disabled = value;
  predictButton.disabled = value || !selectedFile;
  sampleButtons.forEach(button => { button.disabled = value; });
}

function draw(boxes) {
  const scale = Math.min(1000 / Math.max(image.width, image.height), 3);
  canvas.width = Math.max(1, Math.round(image.width * scale));
  canvas.height = Math.max(1, Math.round(image.height * scale));
  context.fillStyle = '#fff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  canvas.hidden = false;
  placeholder.hidden = true;

  const fontSize = Math.max(12, Math.round(Math.min(canvas.width, canvas.height) / 28));
  context.font = `700 ${fontSize}px system-ui`;
  context.textBaseline = 'middle';
  context.lineWidth = Math.max(2, Math.round(fontSize / 6));
  const scaleX = canvas.width / image.width;
  const scaleY = canvas.height / image.height;
  for (const detection of boxes) {
    const [x1, y1, x2, y2] = detection.box;
    const x = x1 * scaleX;
    const y = y1 * scaleY;
    const label = `${detection.class} · ${Math.round(detection.confidence * 100)}%`;
    const labelWidth = context.measureText(label).width + 12;
    const labelHeight = fontSize + 7;
    const labelX = Math.max(0, Math.min(x, canvas.width - labelWidth));
    const labelY = y >= labelHeight ? y - labelHeight : y;
    const color = colors[Number(detection.class)];
    context.strokeStyle = color;
    context.strokeRect(x, y, (x2 - x1) * scaleX, (y2 - y1) * scaleY);
    context.fillStyle = color;
    context.fillRect(labelX, labelY, labelWidth, labelHeight);
    context.fillStyle = '#201b31';
    context.fillText(label, labelX + 6, labelY + labelHeight / 2);
  }
}

function showResults(boxes, message) {
  count.textContent = boxes.length;
  detections.replaceChildren();
  emptyResult.hidden = boxes.length > 0;
  emptyResult.textContent = message;
  for (const detection of boxes) {
    const row = document.createElement('li');
    const label = document.createElement('span');
    label.className = 'result-label';
    const colorKey = document.createElement('span');
    colorKey.className = 'color-key';
    colorKey.style.backgroundColor = colors[Number(detection.class)];
    colorKey.setAttribute('aria-hidden', 'true');
    label.append(colorKey, `เลข ${detection.class}`);
    const score = document.createElement('strong');
    score.textContent = `${Math.round(detection.confidence * 100)}%`;
    row.append(label, score);
    detections.append(row);
  }
}

async function predict() {
  setStatus('กำลังตรวจจับตัวเลข…');
  draw([]);
  showResults([], 'กำลังตรวจจับ…');
  const body = new FormData();
  body.append('file', selectedFile);
  const response = await fetch(`/predict?conf=${Number(confidence.value) / 100}`, { method: 'POST', body });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'ตรวจจับไม่สำเร็จ ลองใหม่อีกครั้ง');
  }
  const boxes = await response.json();
  draw(boxes);
  showResults(boxes, 'ไม่พบตัวเลขที่ผ่านค่าความมั่นใจขั้นต่ำ');
  setStatus(boxes.length ? `พบตัวเลข ${boxes.length} ตำแหน่ง` : 'ไม่พบตัวเลข');
}

async function selectFile(file, sampleId) {
  if (file.size > maxUploadMB * 1024 * 1024) throw new Error(`ไฟล์ภาพต้องมีขนาดไม่เกิน ${maxUploadMB} MB`);
  const bitmap = await createImageBitmap(file).catch(() => {
    throw new Error('เปิดภาพไม่ได้ กรุณาใช้ไฟล์ JPEG, PNG หรือ WebP');
  });
  if (bitmap.width * bitmap.height > 20_000_000) {
    bitmap.close();
    throw new Error('ภาพต้องมีความละเอียดไม่เกิน 20 ล้านพิกเซล');
  }
  if (image) image.close();
  image = bitmap;
  selectedFile = file;
  filename.textContent = sampleId ? `ภาพตัวอย่าง ${sampleId}` : file.name;
  sampleButtons.forEach(button => { button.setAttribute('aria-pressed', String(button.dataset.sample === sampleId)); });
}

async function run({ file, sampleId } = {}) {
  if (busy) return;
  setBusy(true);
  try {
    if (sampleId) {
      const response = await fetch(`/assets/samples/${sampleId}.jpg`);
      if (!response.ok) throw new Error('เปิดภาพตัวอย่างไม่ได้');
      const blob = await response.blob();
      file = new File([blob], `sample-${sampleId}.jpg`, { type: 'image/jpeg' });
    }
    if (file) await selectFile(file, sampleId);
    if (selectedFile) await predict();
  } catch (error) {
    if (emptyResult.textContent === 'กำลังตรวจจับ…') showResults([], 'ยังไม่มีผลตรวจจับ');
    setStatus(error.message, true);
  } finally {
    setBusy(false);
  }
}

dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  const [file] = fileInput.files;
  if (file) run({ file });
  fileInput.value = '';
});
dropzone.addEventListener('dragover', event => {
  event.preventDefault();
  if (!busy) dropzone.classList.add('dragging');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragging'));
dropzone.addEventListener('drop', event => {
  event.preventDefault();
  dropzone.classList.remove('dragging');
  const [file] = event.dataTransfer.files;
  if (file) run({ file });
});
confidence.addEventListener('input', () => { confidenceValue.textContent = `${confidence.value}%`; });
predictButton.addEventListener('click', () => run());
sampleButtons.forEach(button => button.addEventListener('click', () => run({ sampleId: button.dataset.sample })));

async function start() {
  setBusy(true);
  try {
    const response = await fetch('/health');
    if (response.ok) maxUploadMB = (await response.json()).max_upload_mb ?? maxUploadMB;
  } catch {
    // Use the conservative upload limit until the server responds.
  } finally {
    fileLimit.textContent = `JPEG, PNG, WebP · สูงสุด ${maxUploadMB} MB`;
    setBusy(false);
  }
  await run({ sampleId: '1' });
}

start();
