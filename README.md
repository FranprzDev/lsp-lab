# 🧪 LSP Lab — prototipo real de Latent Space Programming

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FranprzDev/lsp-lab/blob/main/LSP_Colab_T4.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Repo](https://img.shields.io/badge/GitHub-FranprzDev%2Flsp--lab-181717?logo=github)](https://github.com/FranprzDev/lsp-lab)

Prototipo **runnable** para tocar latentes de verdad, con pesos congelados: inspeccionar, enmascarar, re-noisear, transportar, amortiguar deriva y steerar atención durante el denoising. Incluye un CLI de imagen (Stable Diffusion 1.5), uno de video liviano para 8 GB (Wan 2.1 1.3B) y un notebook listo para Colab T4.

## ⚠️ Aviso honesto (leé esto primero)

- El **Latent Space Programming (LSP)** de CMU (Shantanu Jaiswal et al., Deepak Pathak lab) se anunció el **2026-12-30** en <https://latent-space-programming.github.io/>. Al armar este repo, **el paper y el código oficial todavía no estaban publicados**.
- El demo de CMU usó **MiniMax-H3** con modelos frontera tipo **GPT-6.2 Sol / GPT-6.3 Astra**. Este repo **no** usa MiniMax-H3 ni replica sus benchmarks ni afirma resultados de Physics-IQ.
- Lo que sí hace: implementar la mecánica *white-box* de LSP sobre modelos Diffusers chicos y abiertos, para que puedas ver y modificar los latentes en cada paso.
- **No hay stubs falsos**: las operaciones de `lsp_ops.py` están testeadas en CPU; los scripts de imagen/video ejecutan hooks reales de Diffusers (`callback_on_step_end` y procesadores de atención). La inferencia GPU con pesos descargados **no se ejecutó en el entorno donde se armó el repo** (sin CUDA). El primer run real en tu RTX 3070 Ti o en Colab es la verificación de esa parte.

## 🧩 Qué hay adentro

| Archivo | Qué hace |
| --- | --- |
| `lsp_ops.py` | Núcleo NumPy/PyTorch: stats de latentes, máscaras espaciales/temporales, `selective_renoise`, `latent_transport`, `blend_latents`, `drift_damp`, `AttentionSteeringState` y validación estricta de configs JSON. |
| `lsp_image.py` | CLI de imagen LSP con SD 1.5 (o `--model`). Hace iteraciones, guarda PNG, `.npy` de latentes, reportes JSON y heatmap de diff. Opcional: LLM propone la próxima config de operaciones. |
| `lsp_video.py` | CLI de video LSP para 8 GB con Wan 2.1 T2V 1.3B, o VACE 1.3B si pasás `--image`. Usa `callback_on_step_end` real, re-noising temporal y reporte por paso. |
| `LSP_Colab_T4.ipynb` | Notebook para Colab T4: instala, testea, corre imagen y tiene celda opcional de video. |
| `test_lsp_ops.py` | Tests CPU con `unittest` (NumPy; agrega el branch PyTorch si `torch` está instalado). |
| `examples/sample_scene.png` | Imagen sintética para el smoke test. **No** hay fotos personales en el repo. |
| `requirements.txt`, `LICENSE`, `.gitignore` | Dependencias, licencia MIT y exclusión de `.venv/`, `outputs/`, pesos, videos y secretos. |

## 🗺️ Cómo se mapea a LSP de CMU

| Idea de LSP | En este repo |
| --- | --- |
| Local denoising (refinar regiones manteniendo el fondo) | `selective_renoise()` + `box_mask()` / `temporal_mask()` / `video_frame_mask()` dentro de los callbacks de denoising. |
| Feature transport | `latent_transport()` y `blend_latents()`: pasos residuales entre ancla y latente actual, con máscara y clamp opcional. |
| Attention steering | `AttentionSteeringState`: suma `log(scale)` a los logits de tokens elegidos en pasos elegidos. En SD usa `SteeringAttnProcessor`; en Wan, `WanSteeringAttnProcessor`. |
| Latent refinement con feedback | Loop de iteraciones de `lsp_image.py`: guarda stats, PNG, snapshot `.npy` y, con `--diff-heatmap`, el mapa de cambio latente. Con `--llm-endpoint` un LLM propone la próxima config dentro de una allow-list. |
| Scene memory / sample reuse / motion planning | **No implementado** en este prototipo. Queda como trabajo futuro. |

La atención steerada es un reweight de logits (multiplica los pesos pre-softmax por `scale`; después softmax renormaliza). Es una aproximación inspeccionable, no una copia del método de CMU.

## 🪟 Instalación en Windows PowerShell (RTX 3070 Ti 8 GB)

Requisitos asumidos: Windows, Python 3.12 y una RTX 3070 Ti de 8 GB. Los comandos están para copiar y pegar en PowerShell.

```powershell
git clone https://github.com/FranprzDev/lsp-lab.git
cd lsp-lab
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Si ya tenés un entorno Python 3.12 con **PyTorch CUDA 12.6** andando, podés reutilizarlo: activalo y corré solo `python -m pip install -r requirements.txt`.

Verificá que la GPU esté disponible:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Tiene que aparecer `True` y `NVIDIA GeForce RTX 3070 Ti`. Después corré los tests:

```powershell
python test_lsp_ops.py
```

> Nota: si PowerShell bloquea la activación del venv, usá el truco de `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` o llamá directamente a `.\.venv\Scripts\python.exe lsp_image.py ...`.

## 🖼️ Imagen LSP con tu foto del perrito

El modelo por defecto es `stable-diffusion-v1-5/stable-diffusion-v1-5` (el mirror vigente; el repo original `runwayml/stable-diffusion-v1-5` fue borrado en agosto de 2024). La primera corrida descarga el modelo.

```powershell
python lsp_image.py `
  --prompt "a golden retriever puppy sitting in a sunny garden, photorealistic" `
  --image "C:\ruta\a\tu\foto-del-perrito.jpg" `
  --mask-box 0.25,0.20,0.75,0.85 `
  --steer-words "puppy,garden" `
  --steer-scale 2.0 `
  --renoise-step 2 `
  --renoise-strength 0.35 `
  --iterations 3 `
  --num-inference-steps 25 `
  --height 512 --width 512 `
  --seed 42 `
  --out-dir outputs\image `
  --diff-heatmap
```

Qué significa cada cosa:

- `--image`: tu foto. El script hace resize-cover + center-crop a `--width` x `--height` antes de pasarla al VAE.
- `--mask-box x0,y0,x1,y1`: coordenadas **normalizadas 0..1** sobre el latente; por ejemplo `0.25,0.20,0.75,0.85` es el centro. Si no la pasás, el re-noising cubre todo el frame.
- `--renoise-step`: paso de denoising (0-indexado) donde se aplica `selective_renoise`. Si el pipeline efectivo tiene menos pasos por `strength`, se clampea al último y queda registrado en el reporte.
- `--renoise-strength`: `alpha` en `[0,1]`; `0` no cambia nada, `1` reemplaza la región por ruido.
- `--steer-words`: busca esas palabras en el tokenizado del prompt y boostea sus posiciones de atención. La alternativa numérica es `--steer-tokens 2,3` (índices de tokens CLIP). Si ponés `--steer-scale` distinto de `1.0` sin tokens ni palabras, se steeran todas las claves de texto.
- `--iterations`: cada iteración guarda `iter_XX.png`, `iter_XX_latents.npy`, `iter_XX_report.json` y, desde la segunda, `iter_XX_diff_heatmap.png` si pasás `--diff-heatmap`.
- `--cpu-offload`, `--attention-slicing`, `--vae-tiling`: opcionales para bajar VRAM (SD 1.5 en fp16 ya entra cómodo en 8 GB; SDXL-Turbo puede necesitar `--cpu-offload`).

Sin foto (texto a imagen) es lo mismo pero sacando `--image`; a partir de la segunda iteración el script convierte el pipeline a img2img con `from_pipe()` para refinar la imagen anterior.

### Probar SDXL-Turbo

```powershell
python lsp_image.py `
  --model stabilityai/sdxl-turbo `
  --prompt "a golden retriever puppy sitting in a sunny garden" `
  --num-inference-steps 4 --guidance-scale 0.0 `
  --iterations 2 --height 512 --width 512 `
  --out-dir outputs\sdxl-turbo --cpu-offload --diff-heatmap
```

SDXL-Turbo usa 1–4 pasos y `guidance_scale=0.0`; es open-access, **no** open-source, revisá su licencia antes de uso comercial.

### Loop con LLM (opcional)

Sin endpoint, las iteraciones usan un preset determinista: menos `alpha`, menos steering y un poco de `drift_damp` hacia los latentes ancla del paso equivalente de la iteración 0.

Con un endpoint compatible con OpenAI:

```powershell
$env:OPENAI_API_KEY = "sk-..."   # no se guarda en el repo
python lsp_image.py `
  --prompt "a golden retriever puppy sitting in a sunny garden, photorealistic" `
  --image "C:\ruta\a\tu\foto-del-perrito.jpg" `
  --mask-box 0.25,0.20,0.75,0.85 --steer-words "puppy,garden" --steer-scale 2.0 `
  --iterations 3 --out-dir outputs\image-llm --diff-heatmap `
  --llm-endpoint "https://api.openai.com/v1/chat/completions" `
  --llm-model "gpt-4o-mini"
Remove-Item Env:OPENAI_API_KEY
```

- Se envía **solo** el prompt y un resumen numérico de stats de latentes (no la imagen).
- La respuesta se parsea como JSON y pasa por una allow-list estricta (`op`, `mask_box`, `alpha`, `renoise_step`, `steer_scale`, etc.); no hay `eval`/`exec`.
- Si falla la API o falta la key, sigue con el preset determinista y lo deja anotado en el reporte.

## 🎬 Video LSP liviano para 8 GB

El default es **Wan-AI/Wan2.1-T2V-1.3B-Diffusers** (Diffusers), en `bf16`/`fp16` con `enable_model_cpu_offload()`, tiling de VAE y attention slicing. La primera corrida descarga varios GB.

```powershell
python lsp_video.py `
  --prompt "A golden retriever puppy runs through a sunny garden, cinematic" `
  --num-frames 33 --steps 15 --height 320 --width 480 `
  --frame-mask 0,16 --renoise-step 7 --renoise-strength 0.30 `
  --steer-scale 1.5 --seed 42 --fps 16 `
  --out-dir outputs\video
```

- `--num-frames`: se ajusta automáticamente a `4k+1` (el VAE temporal de Wan comprime 4 frames por frame latente). 33 es un smoke test corto; 81 es el clip de ~5 s a 16 fps.
- `--frame-mask start,end`: rango de frames de **salida** (0-indexado) que se mapea a frames latentes con `start // 4`, `end // 4`. Si no lo pasás, el re-noising cubre todo el video. `--mask-box` agrega un recorte espacial opcional.
- `--renoise-step`: paso donde se inyecta el ruido selectivo; por defecto `-1` usa `steps // 2`.
- `--steer-scale`: boost de atención sobre las claves de texto en cross-attention de Wan; `--steer-tokens` permite elegir índices (por defecto, todas las claves de texto).
- Salida: `outputs\video\lsp_video.mp4`, `last_frame.png` y `latent_report.json` con stats por paso y stats finales (incluye normas por frame).

### Image-to-video con tu foto (VACE 1.3B)

```powershell
python lsp_video.py `
  --image "C:\ruta\a\tu\foto-del-perrito.jpg" `
  --pipeline vace `
  --prompt "A golden retriever puppy runs through a sunny garden, cinematic" `
  --num-frames 33 --steps 15 --height 320 --width 480 `
  --frame-mask 0,16 --renoise-strength 0.30 --seed 42 `
  --out-dir outputs\video-i2v
```

Usa **Wan-AI/Wan2.1-VACE-1.3B-diffusers** con el primer frame como condición. No se usa Wan I2V 14B porque no entra en 8 GB (necesita bastante más VRAM/RAM aunque se offloadee).

### Si se queda sin memoria (OOM)

- Bajá `--height`/`--width` (múltiplos de 16), `--num-frames` (mínimo 5; probá 17) y `--steps` (por ejemplo 8).
- Cerrá Chrome/Editores/ComfyUI que estén ocupando VRAM.
- Asegurate de tener bastante RAM libre (el offload mueve pesos a RAM) y espacio en disco para los checkpoints.

## ☁️ Open in Colab (T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FranprzDev/lsp-lab/blob/main/LSP_Colab_T4.ipynb)

Link directo: <https://colab.research.google.com/github/FranprzDev/lsp-lab/blob/main/LSP_Colab_T4.ipynb>

En Colab: **Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU** y corré las celdas en orden. El notebook clona el repo, instala, corre `test_lsp_ops.py`, genera la imagen LSP con `examples/sample_scene.png` (o permite subir tu foto) y deja una celda opcional de video con resolución baja.

## 🧪 Verificación y límites honestos

- `python -m py_compile` sobre todos los `.py`: **OK**.
- `LSP_Colab_T4.ipynb`: JSON válido con 13 celdas (9 code, 4 markdown).
- `python test_lsp_ops.py`: **24/24 tests OK** con `torch` CPU 2.16 + `diffusers` 0.44 en el entorno de armado (sin `torch`/`diffusers` quedan 21 OK y 3 skips explícitos). Cubre stats, máscaras, `selective_renoise`, blend/transport/drift, validación de configs, parsing de JSON del LLM, `AttentionSteeringState` y los dos procesadores de atención (SD y Wan) contra módulos reales de Diffusers.
- También se ejecutó el flujo completo en **CPU con modelos diminutos de test** de Hugging Face (`tiny-stable-diffusion-torch`, `tiny-stable-diffusion-xl-pipe`, `Erland/tiny-wan2.1-t2v-debug`): img2img, `from_pipe()`, callback de denoising, steering y export MP4. Eso valida la plomería, no la calidad ni la memoria de los checkpoints reales.
- **No verificado en este entorno**: descarga y ejecución de los pesos reales de SD 1.5 / SDXL-Turbo / Wan 1.3B / VACE 1.3B en GPU. Ese es el próximo paso al correrlo en tu máquina.
- No hay benchmark, métricas inventadas ni promesa de que esto iguale a miniMax-H3 + un LLM frontera. Es un prototipo didáctico e inspeccionable.
- La conducción temporal de VACE y el mapeo de frames son aproximaciones; los límites de scene memory, sample reuse y motion planning de LSP no están implementados.
- Las licencias de los modelos son aparte: SD 1.5 (CreativeML OpenRAIL-M), SDXL-Turbo (licencia propia) y Wan 2.1 (Apache 2.0). Respetá cada una.

## 🔐 Privacidad y secretos

- El repo no contiene fotos personales, tokens, emails ni claves.
- `outputs/`, `.venv/`, `*.pt`, `*.safetensors`, `*.npy` y videos están en `.gitignore`.
- La API key del LLM se lee de `OPENAI_API_KEY` (o `--llm-api-key-env`) y nunca se escribe a disco.

## Licencia

MIT — mirá [LICENSE](LICENSE).
