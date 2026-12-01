# -*- coding: utf-8 -*-
"""Comparador local de V3, V5, EH y CLAHE. El procesamiento se ejecuta en Python."""
from __future__ import annotations

import csv
import io
import json
import os
import time
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from modelo_v3 import calcular_metricas, procesar_imagen_v3v5

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
MAX_UPLOAD_BYTES = int(os.getenv("COMPARADOR_MAX_UPLOAD_MB", "150")) * 1024 * 1024
MAX_IMAGE_PIXELS = int(os.getenv("COMPARADOR_MAX_PIXELS", "50000000"))
MAX_SESSIONS = 1

app = FastAPI(
    title="Comparador de modelos de mejoramiento de imágenes",
    description="Aplicación local para comparar V3, V5, ecualización del histograma y CLAHE.",
    version="1.0.0",
)
app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")

# Se conserva en RAM la imagen inspeccionada y, después del procesamiento, sus resultados.
# No se suben imágenes a ningún servidor remoto ni se escriben automáticamente en disco.
SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()


class ModelParameters(BaseModel):
    porcentaje_conservado: float = Field(97.5, ge=80.0, le=100.0)
    metodo: str = Field("PCHIP", pattern="^(PCHIP|LINEAL|FOURIER)$")
    num_puntos: int = Field(150, ge=2, le=256)
    num_armonicos: int = Field(12, ge=0, le=64)
    paso_busqueda: float = Field(5.0, ge=2.5, le=10.0)
    banda_minima: float = Field(10.0, ge=5.0, le=35.0)
    region_minima: float = Field(30.0, ge=15.0, le=70.0)
    peso_exterior: float = Field(0.55, ge=0.0, le=1.5)
    suavizado_gradiente: float = Field(2.0, ge=0.0, le=5.0)
    fusionar_celdas: bool = True
    umbral_desviacion: float = Field(10.0, ge=0.0, le=60.0)
    proteger_constantes: bool = True
    clahe_limite: float = Field(2.0, ge=0.5, le=5.0)
    clahe_grid: int = Field(8, ge=2, le=16)


def _clean_number(value: Any) -> int | float | str | bool | None:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _metric_dict(image: np.ndarray) -> dict[str, Any]:
    return {key: _clean_number(value) for key, value in calcular_metricas(image).items()}


def _metrics_table(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    table: pd.DataFrame = result["tabla_metricas"]
    local_name = result["nombre_local"]
    row_map = {
        "Original": "Original",
        "V3": "V3 global",
        "V5": local_name,
        "EH": "HE",
        "CLAHE": "CLAHE",
    }
    output: dict[str, dict[str, Any]] = {}
    for label, source_row in row_map.items():
        row = table.loc[source_row]
        output[label] = {str(k): _clean_number(v) for k, v in row.to_dict().items()}
    return output


def _histograms(result: dict[str, Any]) -> dict[str, list[int]]:
    gray = result["resultados_gris"]
    local_name = result["nombre_local"]
    key_map = {
        "Original": "Original",
        "V3": "V3 global",
        "V5": local_name,
        "EH": "HE",
        "CLAHE": "CLAHE",
    }
    return {
        label: np.bincount(np.asarray(gray[source], dtype=np.uint8).ravel(), minlength=256)
        .astype(np.int64).tolist()
        for label, source in key_map.items()
    }


def _v5_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    d = result["diagnostico_seleccion"]
    region = d["region_candidata_3x3"]
    return {
        "gradiente_medio_central": float(d["gradiente_medio_central"]),
        "gradiente_medio_exterior": float(d["gradiente_medio_exterior"]),
        "puntaje_J": float(d["puntaje"]),
        "corte_vertical_px": int(d["corte_vertical_px"]),
        "corte_horizontal_px": int(d["corte_horizontal_px"]),
        "corte_vertical_pct": float(d["corte_vertical_pct"]),
        "corte_horizontal_pct": float(d["corte_horizontal_pct"]),
        "region_candidata_3x3": {
            k: _clean_number(v) for k, v in region.items()
        },
        "grupos_locales_finales": int(len(result["grupos"])),
        "fusion_adaptativa": bool(result["parametros"].get("fusionar_celdas", True)),
    }


def _json_result(session: dict[str, Any]) -> dict[str, Any]:
    result = session.get("result")
    if result is None:
        raise HTTPException(status_code=409, detail="Primero debes procesar la imagen.")
    hists = _histograms(result)
    total = int(session["metadata"]["width"] * session["metadata"]["height"])
    normalized = {
        label: [round(count / total, 12) for count in counts]
        for label, counts in hists.items()
    }
    return {
        "schema": "comparador-imagenes-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": session["metadata"],
        "processing": {
            "duration_seconds": session["duration_seconds"],
            "parameters": session["parameters"],
            "v5_diagnostics": _v5_diagnostics(result),
        },
        "metrics": _metrics_table(result),
        "histograms": {
            "frequency_counts_256_levels": hists,
            "relative_frequencies": normalized,
        },
    }


def _png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    arr = np.asarray(array)
    if arr.ndim == 2:
        image = Image.fromarray(arr.astype(np.uint8), mode="L")
    else:
        image = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _get_image_array(session: dict[str, Any], variant: str) -> np.ndarray:
    if variant == "original":
        return session["original_rgb"]
    result = session.get("result")
    if result is None:
        raise HTTPException(status_code=409, detail="Primero debes procesar la imagen.")
    names = {
        "v3": "V3 global",
        "v5": result["nombre_local"],
        "eh": "HE",
        "clahe": "CLAHE",
    }
    if variant not in names:
        raise HTTPException(status_code=404, detail="Resultado de imagen no encontrado.")
    return result["resultados_visuales"][names[variant]]


def _find_session(image_id: str) -> dict[str, Any]:
    session = SESSIONS.get(image_id)
    if session is None:
        raise HTTPException(status_code=404, detail="La sesión expiró. Vuelve a cargar la imagen.")
    SESSIONS.move_to_end(image_id)
    return session


def _build_csv_metrics(result: dict[str, Any]) -> str:
    table = result["tabla_metricas"].copy()
    table = table.rename(index={
        "V3 global": "V3",
        result["nombre_local"]: "V5",
        "HE": "EH",
    })
    table.index.name = "Modelo"
    return table.reset_index().to_csv(index=False, float_format="%.10g")


def _build_histogram_csv(histograms: dict[str, list[int]]) -> str:
    frame = pd.DataFrame({"Intensidad": np.arange(256), **histograms})
    return frame.to_csv(index=False)


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "application": "comparador-local", "version": app.version}


@app.post("/api/inspect")
async def inspect_image(file: UploadFile = File(...)) -> JSONResponse:
    allowed = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    filename = Path(file.filename or "imagen").name
    suffix = Path(filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=415, detail="Formato no admitido. Usa PNG, JPG, WEBP, BMP o TIFF.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"El archivo supera el límite local configurado de {limit_mb} MB.")
    if not raw:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            image_format = source.format or suffix.lstrip(".").upper()
            original_mode = source.mode
            oriented = ImageOps.exif_transpose(source)
            width, height = oriented.size
            if width * height > MAX_IMAGE_PIXELS:
                limit_mp = MAX_IMAGE_PIXELS / 1_000_000
                raise HTTPException(status_code=413, detail=f"La imagen tiene {width * height:,} píxeles. El límite preventivo actual es {limit_mp:.0f} megapíxeles; puedes ajustarlo en Iniciar_aplicativo.bat o en las variables del entorno.")
            rgb = np.asarray(oriented.convert("RGB"), dtype=np.uint8).copy()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"No se pudo leer la imagen: {exc}") from exc

    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.int64).tolist()
    image_id = uuid.uuid4().hex
    metadata = {
        "filename": filename,
        "format": str(image_format),
        "original_mode": original_mode,
        "width": int(width),
        "height": int(height),
        "channels_after_rgb_conversion": 3,
        "pixels": int(width * height),
        "file_size_bytes": len(raw),
        "analysis_color_space": "Escala de grises para métricas e histogramas; salidas visuales en RGB/Lab según el modelo.",
    }
    SESSIONS[image_id] = {
        "original_rgb": rgb,
        "original_gray": gray,
        "metadata": metadata,
        "original_metrics": _metric_dict(gray),
        "original_histogram": histogram,
        "result": None,
        "duration_seconds": None,
        "parameters": None,
    }
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return JSONResponse({
        "image_id": image_id,
        "metadata": metadata,
        "preview_url": f"/api/image/{image_id}/original",
        "original_metrics": SESSIONS[image_id]["original_metrics"],
        "original_histogram": histogram,
    })


@app.post("/api/process/{image_id}")
def process_image(image_id: str, parameters: ModelParameters = ModelParameters()) -> JSONResponse:
    session = _find_session(image_id)
    started = time.perf_counter()
    try:
        output = procesar_imagen_v3v5(session["original_rgb"], parameters.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"El modelo no pudo procesar esta imagen: {exc}") from exc
    duration = time.perf_counter() - started
    session["result"] = output
    session["duration_seconds"] = round(duration, 6)
    session["parameters"] = parameters.model_dump()
    return JSONResponse({
        "image_id": image_id,
        "duration_seconds": session["duration_seconds"],
        "metrics": _metrics_table(output),
        "histograms": _histograms(output),
        "v5_diagnostics": _v5_diagnostics(output),
        "images": {
            "V3": f"/api/image/{image_id}/v3",
            "V5": f"/api/image/{image_id}/v5",
            "EH": f"/api/image/{image_id}/eh",
            "CLAHE": f"/api/image/{image_id}/clahe",
        },
        "exports": {
            "json": f"/api/export/{image_id}/json",
            "metrics_csv": f"/api/export/{image_id}/metrics.csv",
            "histograms_csv": f"/api/export/{image_id}/histograms.csv",
            "bundle_zip": f"/api/export/{image_id}/bundle.zip",
        },
    })


@app.get("/api/image/{image_id}/{variant}")
def get_image(image_id: str, variant: str) -> Response:
    session = _find_session(image_id)
    array = _get_image_array(session, variant)
    return Response(
        content=_png_bytes(array),
        media_type="image/png",
        headers={"Cache-Control": "no-store", "Content-Disposition": f'inline; filename="{variant}.png"'},
    )


@app.get("/api/export/{image_id}/json")
def export_json(image_id: str) -> Response:
    session = _find_session(image_id)
    content = json.dumps(_json_result(session), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    filename = Path(session["metadata"]["filename"]).stem + "_comparacion.json"
    return Response(content, media_type="application/json; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/export/{image_id}/metrics.csv")
def export_metrics_csv(image_id: str) -> Response:
    session = _find_session(image_id)
    result = session.get("result")
    if result is None:
        raise HTTPException(status_code=409, detail="Primero debes procesar la imagen.")
    content = "\ufeff" + _build_csv_metrics(result)
    return Response(content.encode("utf-8"), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="metricas_comparacion.csv"'})


@app.get("/api/export/{image_id}/histograms.csv")
def export_histograms_csv(image_id: str) -> Response:
    session = _find_session(image_id)
    result = session.get("result")
    if result is None:
        raise HTTPException(status_code=409, detail="Primero debes procesar la imagen.")
    content = "\ufeff" + _build_histogram_csv(_histograms(result))
    return Response(content.encode("utf-8"), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="histogramas_256_niveles.csv"'})


@app.get("/api/export/{image_id}/bundle.zip")
def export_bundle(image_id: str) -> StreamingResponse:
    session = _find_session(image_id)
    result = session.get("result")
    if result is None:
        raise HTTPException(status_code=409, detail="Primero debes procesar la imagen.")
    output = io.BytesIO()
    variants = {
        "original": session["original_rgb"],
        "V3": result["resultados_visuales"]["V3 global"],
        "V5": result["resultados_visuales"][result["nombre_local"]],
        "EH": result["resultados_visuales"]["HE"],
        "CLAHE": result["resultados_visuales"]["CLAHE"],
    }
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for label, array in variants.items():
            archive.writestr(f"imagenes/{label.lower()}.png", _png_bytes(array))
        archive.writestr("datos/resultados.json", json.dumps(_json_result(session), ensure_ascii=False, indent=2, allow_nan=False))
        archive.writestr("datos/metricas_comparacion.csv", "\ufeff" + _build_csv_metrics(result))
        archive.writestr("datos/histogramas_256_niveles.csv", "\ufeff" + _build_histogram_csv(_histograms(result)))
        archive.writestr("LEEME.txt", "Comparación local de V3, V5, EH y CLAHE.\nLas métricas e histogramas se calculan en escala de grises.\nLos histogramas CSV contienen las frecuencias por nivel de intensidad (0-255).\n")
    output.seek(0)
    stem = Path(session["metadata"]["filename"]).stem
    return StreamingResponse(output, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{stem}_comparacion_modelos.zip"'})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
