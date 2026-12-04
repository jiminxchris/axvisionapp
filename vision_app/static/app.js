const state = {
  file: null,
  sampleId: null,
  result: null,
  draftType: null,
  cameraStream: null,
};

const byId = (id) => document.getElementById(id);
const imageInput = byId("image-input");
const imagePreview = byId("image-preview");
const previewEmpty = byId("preview-empty");
const inspectButton = byId("inspect-button");
const reportButtons = [byId("practice-draft"), byId("gemini-draft")];

function showError(id, message) {
  const element = byId(id);
  element.textContent = message;
  element.hidden = !message;
}

function setImage(file, name, sampleId = null) {
  state.file = file;
  state.sampleId = sampleId;
  state.result = null;
  const oldUrl = imagePreview.dataset.objectUrl;
  if (oldUrl) URL.revokeObjectURL(oldUrl);
  const url = URL.createObjectURL(file);
  imagePreview.src = url;
  imagePreview.dataset.objectUrl = url;
  imagePreview.hidden = false;
  previewEmpty.hidden = true;
  byId("file-name").textContent = name;
  inspectButton.disabled = false;
  byId("result-panel").hidden = true;
  reportButtons.forEach((button) => { button.disabled = true; });
  byId("draft-text").value = "";
  byId("draft-text").disabled = true;
  byId("draft-label").hidden = true;
  byId("reviewed-check").checked = false;
  byId("reviewed-check").disabled = true;
  byId("download-word").disabled = true;
  byId("draft-badge").textContent = "검사 후 작성";
  document.querySelectorAll(".sample-button").forEach((button) => {
    button.classList.toggle("selected", button.dataset.sampleId === sampleId);
  });
  showError("inspection-error", "");
  showError("report-error", "");
  showError("download-error", "");
}

async function loadSamples() {
  const response = await fetch("/api/samples");
  if (!response.ok) throw new Error("시험 샘플 목록을 불러오지 못했습니다.");
  const data = await response.json();
  const container = byId("sample-buttons");
  data.samples.forEach((sample, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample-button";
    button.textContent = `샘플 ${String(index + 1).padStart(2, "0")}`;
    button.setAttribute("aria-label", `시험 샘플 ${index + 1}`);
    button.dataset.sampleId = sample.id;
    button.addEventListener("click", async () => {
      try {
        const imageResponse = await fetch(sample.image_url);
        if (!imageResponse.ok) throw new Error("시험 샘플 이미지를 불러오지 못했습니다.");
        const blob = await imageResponse.blob();
        setImage(new File([blob], `${sample.id}.jpg`, { type: "image/jpeg" }), sample.id, sample.id);
      } catch (error) {
        showError("inspection-error", error.message);
      }
    });
    container.append(button);
  });
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error();
    byId("api-status").textContent = "모델 준비됨";
    byId("api-status").classList.add("online");
  } catch {
    byId("api-status").textContent = "모델 사용 불가";
    byId("api-status").classList.add("offline");
  }
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  if (!["image/jpeg", "image/png"].includes(file.type)) {
    showError("inspection-error", "JPG 또는 PNG 이미지 파일을 선택하세요.");
    imageInput.value = "";
    return;
  }
  setImage(file, file.name);
});

inspectButton.addEventListener("click", async () => {
  if (!state.file) return;
  inspectButton.disabled = true;
  inspectButton.textContent = "검사 중…";
  showError("inspection-error", "");
  try {
    let response;
    if (state.sampleId) {
      response = await fetch(`/api/predict-sample/${encodeURIComponent(state.sampleId)}`, { method: "POST" });
    } else {
      const body = new FormData();
      body.append("file", state.file);
      response = await fetch("/api/predict", { method: "POST", body });
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "검사에 실패했습니다.");
    state.result = data;
    showResult(data);
    reportButtons.forEach((button) => { button.disabled = false; });
  } catch (error) {
    showError("inspection-error", error.message);
  } finally {
    inspectButton.disabled = !state.file;
    inspectButton.textContent = "모델로 검사";
  }
});

function showResult(result) {
  const defect = result.label === 1;
  byId("result-badge").textContent = defect ? "불량 판정" : "정상 판정";
  byId("result-badge").classList.toggle("defect", defect);
  byId("result-summary").textContent = result.sample_kind === "held_out_test"
    ? `시험 샘플 결과: ${result.is_correct ? "정답과 일치" : "정답과 다름"} (실제 정답: ${result.true_label ? "불량" : "정상"})`
    : "업로드한 사진에 대한 모델의 분류 결과입니다.";
  byId("result-margin").textContent = Number(result.defect_margin).toFixed(4);
  byId("result-threshold").textContent = Number(result.threshold).toFixed(4);
  byId("result-panel").hidden = false;
  byId("draft-badge").textContent = "검사 완료";
}

async function requestDraft(mode) {
  if (!state.result) return;
  reportButtons.forEach((button) => { button.disabled = true; });
  showError("report-error", "");
  try {
    const response = await fetch("/api/report/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode,
        api_key: mode === "gemini" ? byId("gemini-key").value : null,
        label: state.result.label,
        defect_margin: state.result.defect_margin,
        threshold: state.result.threshold,
        product_name: byId("product-name").value,
        notes: byId("notes").value,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "초안 생성에 실패했습니다.");
    state.draftType = data.draft_type;
    byId("draft-text").value = data.draft_text;
    byId("draft-text").disabled = false;
    byId("draft-label").textContent = data.draft_label;
    byId("draft-label").hidden = false;
    byId("reviewed-check").checked = false;
    byId("reviewed-check").disabled = false;
    byId("download-word").disabled = true;
    byId("draft-badge").textContent = mode === "gemini" ? "Gemini 생성" : "연습 초안";
  } catch (error) {
    showError("report-error", error.message);
  } finally {
    reportButtons.forEach((button) => { button.disabled = false; });
  }
}

byId("practice-draft").addEventListener("click", () => requestDraft("practice"));
byId("gemini-draft").addEventListener("click", () => requestDraft("gemini"));
byId("clear-key").addEventListener("click", () => {
  byId("gemini-key").value = "";
  byId("gemini-key").focus();
});
byId("reviewed-check").addEventListener("change", (event) => {
  byId("download-word").disabled = !event.target.checked || !byId("draft-text").value.trim();
});
byId("draft-text").addEventListener("input", () => {
  byId("download-word").disabled = !byId("reviewed-check").checked || !byId("draft-text").value.trim();
});

byId("download-word").addEventListener("click", async () => {
  if (!state.result || !state.draftType || !byId("reviewed-check").checked) return;
  showError("download-error", "");
  const response = await fetch("/api/report/word", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      reviewed: true,
      draft_type: state.draftType,
      draft_text: byId("draft-text").value,
      label: state.result.label,
      defect_margin: state.result.defect_margin,
      threshold: state.result.threshold,
      product_name: byId("product-name").value,
      notes: byId("notes").value,
    }),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    showError("download-error", data.detail || "Word 파일 생성에 실패했습니다.");
    return;
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "inspection-report.docx";
  link.click();
  URL.revokeObjectURL(url);
});

async function openCamera() {
  showError("inspection-error", "");
  if (!navigator.mediaDevices?.getUserMedia) {
    showError("inspection-error", "이 브라우저에서 카메라를 사용할 수 없습니다. HTTPS 또는 localhost인지 확인하세요.");
    return;
  }
  try {
    state.cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    byId("camera-video").srcObject = state.cameraStream;
    byId("camera-panel").hidden = false;
    byId("camera-open").disabled = true;
    byId("camera-close").disabled = false;
  } catch (error) {
    showError("inspection-error", `카메라를 열지 못했습니다: ${error.message}`);
    closeCamera();
  }
}

function closeCamera() {
  state.cameraStream?.getTracks().forEach((track) => track.stop());
  state.cameraStream = null;
  byId("camera-video").srcObject = null;
  byId("camera-panel").hidden = true;
  byId("camera-open").disabled = false;
  byId("camera-close").disabled = true;
}

byId("camera-open").addEventListener("click", openCamera);
byId("camera-close").addEventListener("click", closeCamera);
byId("camera-capture").addEventListener("click", () => {
  const video = byId("camera-video");
  if (!video.videoWidth || !video.videoHeight) {
    showError("inspection-error", "카메라 영상이 준비되지 않았습니다.");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) {
      showError("inspection-error", "사진을 만들지 못했습니다. 다시 촬영하세요.");
      return;
    }
    setImage(new File([blob], "camera-capture.jpg", { type: "image/jpeg" }), "카메라 촬영 사진");
    closeCamera();
  }, "image/jpeg", 0.92);
});
window.addEventListener("pagehide", closeCamera);

Promise.all([checkHealth(), loadSamples()]).catch((error) => {
  showError("inspection-error", error.message);
});
