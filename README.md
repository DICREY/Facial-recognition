<!-- ...existing code... -->
<div align="center">

# 🔎 Reconocimiento Facial en Tiempo Real

Sistema de detección y reconocimiento facial construido con **OpenCV, YuNet y SFace**.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Face%20AI-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Licencia](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)

</div>

## ✨ Características

- 📷 Captura de video en vivo desde la cámara predeterminada.
- 🧭 Detección facial rápida con el modelo **YuNet**.
- 🧬 Extracción y comparación de características faciales con **SFace**.
- 🪪 Registro de nuevas personas directamente desde la interfaz.
- 🗑️ Eliminación de personas registradas.
- 📍 Visualización de cuadros, nombres, confianza y puntos clave faciales.
- 💾 Persistencia local de los rostros registrados en JSON.
- 🔒 Procesamiento local: las imágenes no se envían a servicios externos.

## 🧠 ¿Cómo funciona?

1. **YuNet** detecta una o varias caras dentro de cada fotograma.
2. **SFace** convierte cada rostro alineado en un vector numérico llamado _feature_.
3. El vector se normaliza y se compara mediante **similitud coseno**.
4. Si la similitud supera `0.363`, se considera que la persona coincide.
5. Durante el registro se toman varias muestras y se obtiene un promedio estable.

```mermaid
flowchart LR
    A[📷 Cámara] --> B[YuNet<br/>Detección]
    B --> C[SFace<br/>Alineación]
    C --> D[Vector facial]
    D --> E{Similitud ≥ 0.363}
    E -->|Sí| F[🪪 Identificar persona]
    E -->|No| G[❓ Desconocido]
```

## 📁 Estructura del proyecto

```text
camera_py/
├── reconocimiento.py                 # Aplicación principal
├── face_detection_yunet_2023mar.onnx # Modelo de detección
├── face_recognition_sface_2021dec.onnx # Modelo de reconocimiento
├── rostros_registrados.json          # Ejemplo/base de rostros registrados
├── LICENSE
└── README.md
```

> Los archivos ONNX pueden descargarse automáticamente si no existen. El archivo de base de datos usado por el código se controla mediante `DB_PATH` dentro de `reconocimiento.py`.

## 🛠️ Requisitos

- Python 3.10 o superior.
- Cámara web compatible.
- Sistema operativo Linux, Windows o macOS.
- Dependencias de OpenCV y NumPy.

## 🚀 Instalación

### 1. Clonar el repositorio

```bash
git clone <URL-DE-TU-REPOSITORIO>
cd camera_py
```

### 2. Crear y activar un entorno virtual

**Linux / macOS**

```bash
python3 -m venv env_camera
source env_camera/bin/activate
```

**Windows**

```powershell
python -m venv env_camera
env_camera\Scripts\activate
```

### 3. Instalar dependencias

```bash
pip install --upgrade pip
pip install opencv-python numpy
```

### 4. Ejecutar la aplicación

```bash
python reconocimiento.py
```

La primera ejecución puede descargar los modelos YuNet y SFace si todavía no están presentes en el proyecto.

## 🎮 Controles

| Tecla | Acción                                            |
| :---: | ------------------------------------------------- |
|  `R`  | Registrar a la persona visible frente a la cámara |
|  `B`  | Borrar una persona por su nombre                  |
|  `Q`  | Cerrar la aplicación                              |
| `ESC` | Cerrar la aplicación                              |

## 🧾 Registro de una persona

1. Pulsa `R`.
2. Introduce el nombre en la terminal.
3. Mira directamente a la cámara y conserva una posición estable.
4. Espera a que finalice la captura de las 15 muestras.
5. La aplicación calcula el vector promedio y guarda el registro.

Para borrar a alguien, pulsa `B` e introduce exactamente el nombre registrado.

## ⚙️ Configuración

Puedes ajustar estos valores al inicio de `reconocimiento.py`:

```python
UMBRAL = 0.363           # Sensibilidad de coincidencia
MUESTRAS_REGISTRO = 15   # Número de muestras por persona
CADA_N_FRAMES = 3        # Intervalo entre capturas
```

- Un **umbral más alto** reduce falsos positivos, pero puede rechazar coincidencias válidas.
- Un **umbral más bajo** permite reconocer coincidencias con mayor facilidad, pero puede aumentar los errores.
- Para usar otra cámara, modifica `cv2.VideoCapture(0)` indicando otro índice, por ejemplo `1` o `2`.

## 🧩 Modelos utilizados

| Modelo | Función                                | Archivo                               |
| ------ | -------------------------------------- | ------------------------------------- |
| YuNet  | Detección de rostros y puntos faciales | `face_detection_yunet_2023mar.onnx`   |
| SFace  | Comparación y reconocimiento           | `face_recognition_sface_2021dec.onnx` |

## 🧯 Solución de problemas

### La cámara no se abre

- Comprueba que ninguna otra aplicación esté usando la cámara.
- Prueba otro índice en `cv2.VideoCapture(0)`.
- Verifica los permisos de cámara en tu sistema operativo.

### No se puede crear la ventana de video

En Linux con Wayland, el proyecto usa `xcb` para Qt mediante:

```python
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
```

Si persiste el problema, prueba ejecutar desde una sesión X11 o instala los componentes gráficos necesarios.

### Se reconoce a una persona como desconocida

- Mejora la iluminación.
- Mira de frente a la cámara al registrar.
- Evita movimientos rápidos durante el registro.
- Registra de nuevo a la persona o ajusta el umbral de similitud.

## 🔐 Privacidad

El sistema procesa el video localmente y guarda únicamente los vectores faciales derivados de los registros. No realiza envío automático de imágenes a Internet. Conviene informar a las personas registradas y usar una base de datos protegida si se despliega en un entorno compartido.

## 🤝 Contribuciones

Las contribuciones son bienvenidas:

1. Haz un _fork_ del proyecto.
2. Crea una rama para tu cambio.
3. Realiza tus modificaciones y pruebas.
4. Abre un _pull request_ con una descripción clara.

## 📄 Licencia

Este proyecto se distribuye bajo la licencia incluida en [LICENSE](LICENSE).

<div align="center">

Hecho con Python, OpenCV y visión por computadora.

</div>
