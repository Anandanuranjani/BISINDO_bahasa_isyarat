// =============================================================
//  KONFIGURASI
// =============================================================
const FLASK_URL = "http://127.0.0.1:5000";
const SEQUENCE_LENGTH = 60;

const RF_VOTE_WINDOW = 5;

// =============================================================
//  STATE
// =============================================================
let currentMode = "lstm";
let sequence = [];
let rfVoteBuffer = [];
let isPredicting = false;

// =============================================================
//  DOM ELEMENTS
// =============================================================
const videoEl = document.getElementById("webcam");
const canvasEl = document.getElementById("output_canvas");
const ctx = canvasEl.getContext("2d");
const predEl = document.getElementById("prediction");
const confEl = document.getElementById("confidence");
const confFill = document.getElementById("conf-fill");

canvasEl.width = 640;
canvasEl.height = 480;

// =============================================================
//  MODE SWITCH
// =============================================================
function switchMode(mode) {
  currentMode = mode;
  sequence = [];
  rfVoteBuffer = [];

  document.getElementById("mode-lstm").className =
    mode === "lstm" ? "mode-pill active" : "mode-pill";
  document.getElementById("mode-rf").className =
    mode === "rf" ? "mode-pill active" : "mode-pill";

  predEl.textContent = "—";
  confEl.textContent = "0%";
  confFill.style.width = "0%";
}

// =============================================================
//  MEDIAPIPE CALLBACK
// =============================================================
function onResults(results) {
  ctx.save();
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

  ctx.translate(canvasEl.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(results.image, 0, 0, canvasEl.width, canvasEl.height);

  if (results.multiHandLandmarks?.length) {
    const allHands = results.multiHandLandmarks;
    const handedness = results.multiHandedness || [];

    for (const lms of allHands) drawLandmarks(lms);

    let rightUserHand = null;
    let leftUserHand = null;

    for (let i = 0; i < allHands.length; i++) {
      const mpLabel = (handedness[i]?.label || "").toLowerCase();
      if (mpLabel === "left") {
        rightUserHand = allHands[i];
      } else if (mpLabel === "right") {
        leftUserHand = allHands[i];
      } else {
        if (!rightUserHand) rightUserHand = allHands[i];
        else if (!leftUserHand) leftUserHand = allHands[i];
      }
    }

    // Fitur RF
    let features_rf = [];
    for (const lms of [rightUserHand, leftUserHand]) {
      if (lms) {
        const xs = lms.map((lm) => lm.x);
        const ys = lms.map((lm) => lm.y);
        const min_x = Math.min(...xs);
        const min_y = Math.min(...ys);

        for (const lm of lms) {
          features_rf.push(lm.x - min_x);
          features_rf.push(lm.y - min_y);
        }
      } else {
        for (let k = 0; k < 42; k++) features_rf.push(0);
      }
    }

    // Fitur LSTM
    let features_lstm = [];
    const lstmHands = [];
    if (rightUserHand) lstmHands.push(rightUserHand);
    if (leftUserHand) lstmHands.push(leftUserHand);
    const handsForLstm =
      lstmHands.length > 0 ? lstmHands : allHands.slice(0, 2);

    for (const lms of handsForLstm) {
      const wrist = lms[0];
      for (const lm of lms) {
        features_lstm.push(lm.x - wrist.x);
        features_lstm.push(lm.y - wrist.y);
        features_lstm.push(lm.z - wrist.z);
      }
    }
    if (handsForLstm.length < 2) {
      for (let k = 0; k < 63; k++) features_lstm.push(0);
    }

    if (currentMode === "lstm") {
      sequence.push(features_lstm);
      if (sequence.length > SEQUENCE_LENGTH) sequence.shift();

      if (sequence.length === SEQUENCE_LENGTH && !isPredicting) {
        sendToFlask("/predict", { keypoints: [...sequence] }, handleLstmResult);
      }
    } else {
      if (!isPredicting) {
        sendToFlask("/predict_rf", { features: features_rf }, handleRfResult);
      }
    }
  }

  ctx.restore();
}

// =============================================================
//  API COMMUNICATION
// =============================================================
async function sendToFlask(endpoint, payload, callback) {
  isPredicting = true;
  try {
    const res = await fetch(`${FLASK_URL}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (callback) callback(data);
  } catch (e) {
    // diam, biarkan UI tetap menampilkan hasil terakhir
  } finally {
    setTimeout(
      () => {
        isPredicting = false;
      },
      currentMode === "rf" ? 80 : 0,
    );
  }
}

// =============================================================
//  PREDICTION HANDLERS
// =============================================================
function handleLstmResult(data) {
  if (!data.prediction) return;
  updateResultUI(data.prediction, data.confidence);
}

function handleRfResult(data) {
  if (!data.prediction) return;

  rfVoteBuffer.push(data.prediction);
  if (rfVoteBuffer.length > RF_VOTE_WINDOW) rfVoteBuffer.shift();

  const winner = majority(rfVoteBuffer);
  updateResultUI(winner, data.confidence);
}

// =============================================================
//  UTILITY HELPERS
// =============================================================
function majority(arr) {
  const freq = {};
  let max = 0;
  let winner = arr[arr.length - 1];
  for (const v of arr) {
    freq[v] = (freq[v] || 0) + 1;
    if (freq[v] > max) {
      max = freq[v];
      winner = v;
    }
  }
  return winner;
}

function updateResultUI(label, conf) {
  const pct = Math.round((conf || 0) * 100);
  predEl.textContent = label;
  confEl.textContent = pct + "%";
  confFill.style.width = pct + "%";
}

function drawLandmarks(lms) {
  const bones = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
    [5, 9], [9, 13], [13, 17],
  ];
  ctx.strokeStyle = "rgba(255,255,255,0.85)";
  ctx.lineWidth = 2;
  for (const [a, b] of bones) {
    ctx.beginPath();
    ctx.moveTo(lms[a].x * canvasEl.width, lms[a].y * canvasEl.height);
    ctx.lineTo(lms[b].x * canvasEl.width, lms[b].y * canvasEl.height);
    ctx.stroke();
  }
  for (const lm of lms) {
    ctx.beginPath();
    ctx.arc(lm.x * canvasEl.width, lm.y * canvasEl.height, 4, 0, 2 * Math.PI);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
  }
}

// =============================================================
//  MEDIAPIPE INITIALIZATION
// =============================================================
const handsMP = new Hands({
  locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`,
});

handsMP.setOptions({
  maxNumHands: 2,
  modelComplexity: 1,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5,
});
handsMP.onResults(onResults);

const camera = new Camera(videoEl, {
  onFrame: async () => {
    await handsMP.send({ image: videoEl });
  },
  width: 640,
  height: 480,
});
camera.start();

switchMode("lstm");