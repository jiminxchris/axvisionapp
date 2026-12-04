from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Literal

from docx import Document
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.requests import Request

from vision_app.ml import decode_image, load_model_bundle, predict_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"
SAMPLE_MANIFEST = PROJECT_ROOT / "artifacts" / "demo_samples.json"
STATIC_DIR = PROJECT_ROOT / "vision_app" / "static"
PUBLIC_SAMPLES = PROJECT_ROOT / "public" / "samples"
DISCLAIMER = (
    "금속 표면 데이터 학습용 교육 모델입니다. 임의 제품의 품질을 보증하거나 "
    "생산 판정을 대체하지 않습니다."
)
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

app = FastAPI(title="KolektorSDD 교육용 검사 앱", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    safe_errors = [
        {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@lru_cache(maxsize=1)
def get_model_bundle() -> dict:
    return load_model_bundle(ARTIFACT_PATH)


def read_sample_manifest() -> list[dict]:
    if not SAMPLE_MANIFEST.is_file():
        raise HTTPException(
            status_code=503,
            detail="시험 샘플이 없습니다. `python train.py`를 먼저 실행하세요.",
        )
    payload = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
    return payload["samples"]


def predict_bytes(image_bytes: bytes) -> dict:
    try:
        image = decode_image(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        return predict_image(image, get_model_bundle())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class ReportDraftRequest(BaseModel):
    mode: Literal["practice", "gemini"]
    api_key: str | None = Field(default=None, max_length=512)
    label: Literal[0, 1]
    defect_margin: float
    threshold: float
    product_name: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=3000)


class WordReportRequest(BaseModel):
    reviewed: bool
    draft_type: Literal["practice", "gemini"]
    draft_text: str = Field(min_length=1, max_length=12000)
    label: Literal[0, 1]
    defect_margin: float
    threshold: float
    product_name: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=3000)


def report_context(request: ReportDraftRequest | WordReportRequest) -> dict:
    return {
        "판정": "불량" if request.label else "정상",
        "원시 결정 점수": request.defect_margin,
        "적용 임계값": request.threshold,
        "점수 안내": "확률이나 정확도가 아니며 보정된 불량 확률이 아닙니다.",
        "제품명": request.product_name.strip() or "미입력",
        "메모": request.notes.strip() or "미입력",
    }


def make_practice_draft(context: dict) -> str:
    return (
        "검사 결과 요약\n"
        f"- 판정: {context['판정']}\n"
        f"- 원시 결정 점수: {context['원시 결정 점수']:.4f} "
        f"(확률·정확도·신뢰도가 아님)\n"
        f"- 적용 임계값: {context['적용 임계값']:.4f}\n"
        f"- 제품명: {context['제품명']}\n"
        f"- 메모: {context['메모']}\n\n"
        "검토 의견\n"
        "이 결과는 제공된 사진에 대한 교육용 모델의 출력입니다. "
        "필요한 경우 작업자가 실제 제품과 검사 기준을 확인하고 판정을 검토하세요.\n\n"
        f"고지: {DISCLAIMER}"
    )


def call_gemini(api_key: str, prompt: str) -> str:
    request_body = json.dumps(
        {"contents": [{"parts": [{"text": prompt}]}]},
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        GEMINI_URL,
        data=request_body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response_body = response.read(1_000_001)
        if len(response_body) > 1_000_000:
            raise HTTPException(status_code=502, detail="Gemini 응답이 허용 크기를 넘었습니다.")
    except urllib.error.HTTPError as exc:
        status = exc.code
        exc.close()
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API 요청이 실패했습니다 (HTTP {status}). 키·쿼터·모델 상태를 확인하세요.",
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Gemini API에 연결하지 못했습니다. 네트워크 상태를 확인하세요.",
        ) from exc
    try:
        response_json = json.loads(response_body)
        text = "".join(
            part.get("text", "")
            for candidate in response_json["candidates"]
            for part in candidate["content"]["parts"]
            if isinstance(part.get("text"), str)
        ).strip()
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Gemini API가 읽을 수 있는 보고서 초안을 반환하지 않았습니다.",
        ) from exc
    if not text:
        raise HTTPException(
            status_code=502,
            detail="Gemini API 응답에 보고서 초안이 없습니다.",
        )
    return text


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    try:
        get_model_bundle()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "model": "HOG + brightness / LogisticRegression"}


@app.get("/api/samples")
def list_samples() -> dict:
    samples = read_sample_manifest()
    return {
        "samples": [
            {"id": sample["id"], "image_url": f"/api/samples/{sample['id']}/image"}
            for sample in samples
        ]
    }


@app.get("/api/samples/{sample_id}/image")
def get_sample_image(sample_id: str) -> FileResponse:
    sample = next(
        (item for item in read_sample_manifest() if item["id"] == sample_id),
        None,
    )
    if sample is None:
        raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
    sample_path = PROJECT_ROOT / sample["image_path"]
    if not sample_path.is_file():
        raise HTTPException(status_code=503, detail="시험 샘플 이미지 파일이 없습니다.")
    return FileResponse(sample_path, media_type="image/jpeg")


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)) -> dict:
    image_bytes = await file.read(15 * 1024 * 1024 + 1)
    await file.close()
    result = predict_bytes(image_bytes)
    result["sample_kind"] = "upload"
    return result


@app.post("/api/predict-sample/{sample_id}")
def predict_sample(sample_id: str) -> dict:
    sample = next(
        (item for item in read_sample_manifest() if item["id"] == sample_id),
        None,
    )
    if sample is None:
        raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
    sample_path = PROJECT_ROOT / sample["image_path"]
    if not sample_path.is_file():
        raise HTTPException(status_code=503, detail="시험 샘플 이미지 파일이 없습니다.")
    result = predict_bytes(sample_path.read_bytes())
    result["sample_kind"] = "held_out_test"
    result["true_label"] = int(sample["label"])
    result["is_correct"] = result["label"] == int(sample["label"])
    return result


@app.post("/api/report/draft")
def create_draft(request: ReportDraftRequest) -> dict:
    context = report_context(request)
    if request.mode == "practice":
        return {
            "draft_type": "practice",
            "draft_label": "연습용 초안 (생성형 AI 미사용)",
            "draft_text": make_practice_draft(context),
        }
    api_key = (request.api_key or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Gemini 생성을 선택한 경우 API 키를 입력해야 합니다.",
        )
    prompt = (
        "한국어 검사 보고서 초안을 작성하세요. 아래에 제공된 검사 결과와 "
        "사용자 입력만 활용하고, 사실을 추가로 만들어내지 마세요. 점수를 "
        "확률·정확도·신뢰도로 표현하지 마세요. 교육용 참고 결과임을 밝히고 "
        "사람의 검토가 필요하다고 명시하세요.\n"
        f"{json.dumps(context, ensure_ascii=False)}"
    )
    draft = call_gemini(api_key, prompt)
    return {
        "draft_type": "gemini",
        "draft_label": "Gemini 생성 초안 (사람 검토 필요)",
        "draft_text": draft,
    }


@app.post("/api/report/word")
def download_word(request: WordReportRequest) -> StreamingResponse:
    if not request.reviewed:
        raise HTTPException(
            status_code=400,
            detail="Word 다운로드 전에 초안을 수정·검토했음을 확인해야 합니다.",
        )
    document = Document()
    document.add_heading("금속 표면 검사 보고서 초안", 0)
    document.add_paragraph(f"작성 시각: {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}")
    document.add_paragraph(f"초안 종류: {'Gemini 생성' if request.draft_type == 'gemini' else '연습용 (생성형 AI 미사용)'}")
    document.add_heading("검사 결과", level=1)
    context = report_context(request)
    for key in ("판정", "원시 결정 점수", "적용 임계값", "점수 안내", "제품명", "메모"):
        value = context[key]
        if isinstance(value, float):
            value = f"{value:.4f}"
        document.add_paragraph(f"{key}: {value}")
    document.add_heading("검토된 초안", level=1)
    for paragraph in request.draft_text.splitlines():
        document.add_paragraph(paragraph)
    document.add_heading("교육용 고지", level=1)
    document.add_paragraph(DISCLAIMER)
    buffer = BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="inspection-report.docx"'},
    )
