import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const ALARM_SECONDS = 2;
const video = document.getElementById("video");
const statusText = document.getElementById("status");
const canvas = document.createElement("canvas");
canvas.width = canvas.height = 64;
const ctx = canvas.getContext("2d", { willReadFrequently: true });
let session, faces, audio, beep, closedSince = null;

document.getElementById("start").onclick = async (e) => {
  e.target.disabled = true;
  audio = new AudioContext();
  statusText.textContent = "Loading...";
  session = await ort.InferenceSession.create("model.onnx");
  const files = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  faces = await FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" },
    runningMode: "VIDEO"
  });
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true });
  await video.play();
  loop();
};

// crop one eye using its two corner points, then run the model
async function isClosed(a, b) {
  const w = video.videoWidth, h = video.videoHeight;
  const size = 1.3 * Math.hypot((b.x - a.x) * w, (b.y - a.y) * h);
  const cx = (a.x + b.x) / 2 * w, cy = (a.y + b.y) / 2 * h;
  ctx.drawImage(video, cx - size / 2, cy - size / 2, size, size, 0, 0, 64, 64);
  const p = ctx.getImageData(0, 0, 64, 64).data;
  const input = new Float32Array(64 * 64);
  for (let i = 0; i < input.length; i++) {
    const gray = 0.299 * p[4 * i] + 0.587 * p[4 * i + 1] + 0.114 * p[4 * i + 2];
    input[i] = (gray / 255 - 0.5) / 0.5;
  }
  const out = await session.run({ image: new ort.Tensor("float32", input, [1, 1, 64, 64]) });
  return out.output.data[0] > out.output.data[1];
}

function alarm(on) {
  if (on && !beep) {
    beep = audio.createOscillator();
    beep.frequency.value = 880;
    beep.connect(audio.destination);
    beep.start();
  } else if (!on && beep) {
    beep.stop();
    beep = null;
  }
}

async function loop() {
  const face = faces.detectForVideo(video, performance.now()).faceLandmarks[0];
  let closed = false;
  if (face) {
    const left = await isClosed(face[33], face[133]);
    const right = await isClosed(face[362], face[263]);
    closed = left && right;
  }
  closedSince = closed ? closedSince ?? performance.now() : null;
  const sleeping = closed && performance.now() - closedSince >= ALARM_SECONDS * 1000;
  alarm(sleeping);
  statusText.textContent = !face ? "No face" : sleeping ? "WAKE UP!" : closed ? "Eyes closed" : "Eyes open";
  requestAnimationFrame(loop);
}
