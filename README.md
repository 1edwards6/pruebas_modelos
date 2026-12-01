# ImageLab — Comparador local de modelos

Aplicación local para comparar, sobre una misma imagen, los resultados de:

- **V3:** transformación global del histograma.
- **V5:** transformación local con fusión adaptativa y selección de cuadrícula mediante gradiente.
- **EH:** ecualización convencional del histograma.
- **CLAHE:** ecualización adaptativa limitada por contraste.

El núcleo matemático original se conserva en `modelo_v3.py`. La interfaz se construye con HTML, CSS y JavaScript; FastAPI conecta el navegador con Python. No requiere Streamlit ni una cuenta de servicio externa.

## Requisitos

- Windows 10/11.
- Python 3.14 instalado y disponible mediante el lanzador de Windows `py` (`py -3.14`).
- Conexión a Internet solo para la instalación inicial de las dependencias.

## Inicio rápido

1. Descomprime o clona el repositorio en una carpeta local.
2. Ejecuta `Iniciar_aplicativo.bat`.
3. En el primer inicio se crea `.venv` y se instalan las dependencias.
4. El navegador se abre en `http://127.0.0.1:8000`.
5. Carga una imagen, revisa el histograma original y pulsa **Procesar los cuatro modelos**.

El servidor se ejecuta enlazado únicamente a `127.0.0.1`. Para detenerlo, cierra la ventana minimizada **ImageLab - servidor local** o pulsa `Ctrl+C` en ella.

## Instalación manual

Desde una terminal abierta en la carpeta del proyecto:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Luego abre `http://127.0.0.1:8000`.

## Qué muestra y exporta

- Vista previa e histograma de la imagen original.
- Resultados visuales V3, V5, EH y CLAHE, con vista ampliada y descarga PNG.
- Histogramas individuales de 256 niveles, representados como frecuencia relativa y descargables como PNG.
- Tabla comparativa de las métricas ya implementadas por el núcleo matemático.
- Diagnóstico de la selección por gradiente de V5.
- Exportación de métricas CSV, histogramas CSV, datos JSON y paquete ZIP con imágenes y datos.

El JSON incluye los conteos de los 256 niveles y las frecuencias relativas para la imagen original y cada uno de los cuatro resultados, además de los parámetros y el diagnóstico de V5. Es el formato principal para análisis posterior automatizado.

## Convenciones metodológicas

- Los histogramas y las métricas se calculan sobre la imagen en escala de grises, de acuerdo con el núcleo V3v5 existente.
- En imágenes a color, las imágenes procesadas se generan sustituyendo la luminancia en el espacio Lab, según el código original.
- **V3** y **V5** se obtienen en una misma ejecución del núcleo: V3 corresponde al resultado global y V5 al resultado local con fusión adaptativa y selección por gradiente.
- EH y CLAHE utilizan las implementaciones OpenCV presentes en el núcleo original.
- El tiempo que se informa es el tiempo total de la ejecución conjunta de los cuatro métodos; no se presenta como tiempo individual por método.

## Uso de imágenes y memoria

Las imágenes se mantienen en memoria RAM durante la sesión. No se guardan automáticamente en una carpeta ni se transmiten a un servicio remoto. La aplicación conserva una sesión de imagen a la vez para limitar el uso de memoria.

Límites preventivos predeterminados:

- Archivo de entrada: 150 MB.
- Imagen de entrada: 50 megapíxeles.

Se pueden ajustar con las variables de entorno `COMPARADOR_MAX_UPLOAD_MB` y `COMPARADOR_MAX_PIXELS` antes de iniciar el servidor. Subir esos límites no garantiza que el equipo tenga RAM suficiente: el modelo V5 crea matrices intermedias y el consumo depende del tamaño y la memoria disponible.

## Estructura

```text
Comparador_Modelos_Imagenes_Local/
├── main.py
├── modelo_v3.py
├── requirements.txt
├── Iniciar_aplicativo.bat
├── README.md
└── frontend/
    ├── index.html
    ├── styles.css
    └── app.js
```

## Desarrollo y GitHub

No subas `.venv/` al repositorio. Ya está excluido mediante `.gitignore`. El repositorio contiene el código; cada asesor instala las dependencias localmente al ejecutar el lanzador por primera vez.
