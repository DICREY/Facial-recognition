"""
Reconocimiento de tapas en tiempo real con OpenCV.

Guarda las fotos en tapasFotos/<categoria>/ (por ejemplo, tapaRoja/*.jpg)
y ejecuta:
    python reconocimiento.py

Controles:
    r -> volver a cargar las categorías y sus fotos
    q o ESC -> salir
"""

import os
import re
import unicodedata

if os.name == "posix":
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(DIR, "tapasFotos")
EXTENSIONES_IMAGEN = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
TAMANO_IMAGEN = (128, 128)
NOMBRE_VENTANA = "Reconocimiento de tapas"
COLORES_CATEGORIA = {
    "rojo": (45, 55, 230),
    "roja": (45, 55, 230),
    "red": (45, 55, 230),
    "negro": (45, 45, 45),
    "negra": (45, 45, 45),
    "black": (45, 45, 45),
    "blanco": (238, 238, 238),
    "blanca": (238, 238, 238),
    "white": (238, 238, 238),
    "azul": (220, 110, 30),
    "blue": (220, 110, 30),
    "verde": (55, 165, 65),
    "green": (55, 165, 65),
    "amarillo": (30, 210, 245),
    "amarilla": (30, 210, 245),
    "yellow": (30, 210, 245),
    "naranja": (20, 130, 245),
    "orange": (20, 130, 245),
    "rosa": (200, 100, 235),
    "pink": (200, 100, 235),
    "morado": (160, 65, 150),
    "morada": (160, 65, 150),
    "violeta": (160, 65, 150),
    "purple": (160, 65, 150),
    "gris": (128, 128, 128),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "marron": (42, 42, 165),
    "cafe": (42, 42, 165),
    "brown": (42, 42, 165),
    "dorado": (20, 180, 220),
    "gold": (20, 180, 220),
    "plateado": (192, 192, 192),
    "silver": (192, 192, 192),
}


def normalizar(vector):
    vector = np.asarray(vector, dtype=np.float32).flatten()
    return vector / (np.linalg.norm(vector) + 1e-9)


def extraer_caracteristicas(imagen):
    """Combina el color HSV y un histograma espacial de gradientes."""
    imagen = cv2.resize(imagen, TAMANO_IMAGEN, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
    histograma_color = cv2.calcHist(
        [hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]
    )
    histograma_color = normalizar(histograma_color)

    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    gradiente_x = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3)
    gradiente_y = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3)
    magnitud, angulo = cv2.cartToPolar(gradiente_x, gradiente_y, angleInDegrees=True)
    angulo %= 180

    descriptor_forma = []
    tamano_celda = 16
    for y in range(0, TAMANO_IMAGEN[1], tamano_celda):
        for x in range(0, TAMANO_IMAGEN[0], tamano_celda):
            celda_angulos = angulo[y:y + tamano_celda, x:x + tamano_celda]
            celda_magnitudes = magnitud[y:y + tamano_celda, x:x + tamano_celda]
            histograma, _ = np.histogram(
                celda_angulos, bins=9, range=(0, 180), weights=celda_magnitudes
            )
            descriptor_forma.extend(histograma)
    descriptor_forma = normalizar(descriptor_forma)

    return normalizar(np.concatenate((histograma_color, descriptor_forma)))


def leer_imagen(ruta):
    """Lee también rutas con caracteres no ASCII en Windows."""
    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
    except OSError:
        return None
    if datos.size == 0:
        return None
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def cargar_dataset():
    os.makedirs(DATASET_DIR, exist_ok=True)
    dataset = {}

    for categoria in sorted(os.listdir(DATASET_DIR)):
        carpeta = os.path.join(DATASET_DIR, categoria)
        if not os.path.isdir(carpeta):
            continue

        caracteristicas = []
        for nombre_archivo in sorted(os.listdir(carpeta)):
            if not nombre_archivo.lower().endswith(EXTENSIONES_IMAGEN):
                continue
            ruta = os.path.join(carpeta, nombre_archivo)
            imagen = leer_imagen(ruta)
            if imagen is None:
                print(f"No se pudo leer la imagen: {ruta}")
                continue
            caracteristicas.append(extraer_caracteristicas(imagen))

        if caracteristicas:
            dataset[categoria] = caracteristicas
        else:
            print(f"La carpeta '{categoria}' no contiene fotos válidas.")

    return dataset


def clasificar(caracteristicas, dataset):
    """Devuelve la categoría con mayor similitud y su puntuación."""
    mejor_categoria, mejor_puntuacion = None, -1.0
    for categoria, ejemplos in dataset.items():
        puntuaciones = sorted(
            (float(np.dot(caracteristicas, ejemplo)) for ejemplo in ejemplos),
            reverse=True,
        )
        puntuacion = float(np.mean(puntuaciones[:3]))
        if puntuacion > mejor_puntuacion:
            mejor_categoria, mejor_puntuacion = categoria, puntuacion
    return mejor_categoria, mejor_puntuacion


def recuadro_central(frame):
    alto, ancho = frame.shape[:2]
    lado = int(min(alto, ancho) * 0.75)
    x = (ancho - lado) // 2
    y = (alto - lado) // 2
    return frame[y:y + lado, x:x + lado], (x, y, lado)


def separar_nombre_categoria(categoria):
    nombre = re.sub(r"(?<=[a-záéíóúñ])(?=[A-ZÁÉÍÓÚÑ])", " ", categoria)
    nombre = unicodedata.normalize("NFD", nombre)
    nombre = "".join(
        caracter for caracter in nombre
        if unicodedata.category(caracter) != "Mn"
    )
    return re.findall(r"[a-z0-9]+", nombre.lower())


def nombre_legible(categoria):
    palabras = separar_nombre_categoria(categoria)
    if palabras and palabras[0] in ("tapa", "tapas"):
        palabras.pop(0)
    return "Tapa " + " ".join(palabras) if palabras else categoria


def color_categoria(categoria):
    for palabra in separar_nombre_categoria(categoria):
        if palabra in COLORES_CATEGORIA:
            return COLORES_CATEGORIA[palabra]
    return (195, 160, 35)


def dibujar_texto(frame, texto, posicion, escala, color, grosor=1):
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        frame, texto, posicion, fuente, escala, (10, 14, 18),
        grosor + 3, cv2.LINE_AA,
    )
    cv2.putText(
        frame, texto, posicion, fuente, escala, color, grosor, cv2.LINE_AA
    )


def dibujar_interfaz(
    frame, categoria, puntuacion, cantidad_categorias, cantidad_fotos
):
    alto, ancho = frame.shape[:2]
    color = color_categoria(categoria) if categoria else (195, 160, 35)

    overlay = frame.copy()
    panel_derecha = min(ancho - 12, 480)
    panel_abajo = min(alto - 12, 124)
    cv2.rectangle(overlay, (12, 12), (panel_derecha, panel_abajo), (20, 27, 35), -1)
    cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)

    dibujar_texto(
        frame, "RECONOCIMIENTO DE TAPAS", (25, 39), 0.58, (225, 230, 235), 1
    )
    if categoria:
        cv2.circle(frame, (39, 72), 18, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(frame, (39, 72), 15, (35, 40, 45), -1, cv2.LINE_AA)
        cv2.circle(frame, (39, 72), 11, color, -1, cv2.LINE_AA)
        dibujar_texto(
            frame, nombre_legible(categoria), (67, 78), 0.78,
            (255, 255, 255), 2,
        )
        detalle = (
            f"Parecido con las fotos: {puntuacion * 100:.0f}%"
            f"   |   {cantidad_categorias} categorias, {cantidad_fotos} fotos"
        )
    else:
        dibujar_texto(
            frame, "No hay fotos para clasificar", (25, 76), 0.62,
            (255, 220, 160), 2,
        )
        detalle = "Agrega fotos en tapasFotos, una subcarpeta por categoria"

    dibujar_texto(frame, detalle, (25, 105), 0.43, (205, 215, 220), 1)

    _, (x, y, lado) = recuadro_central(frame)
    cv2.rectangle(frame, (x, y), (x + lado, y + lado), (25, 30, 35), 6)
    cv2.rectangle(frame, (x, y), (x + lado, y + lado), color, 3)

    indicaciones = (
        "Centra una tapa en el recuadro   |   R: recargar fotos   |   Q: salir"
    )
    cv2.rectangle(
        frame, (10, alto - 39), (ancho - 10, alto - 9), (20, 27, 35), -1
    )
    dibujar_texto(
        frame, indicaciones, (18, alto - 18), 0.48, (240, 240, 240), 1
    )


def main():
    dataset = cargar_dataset()
    if dataset:
        print("Categorías cargadas:", ", ".join(dataset))
    else:
        print(
            "No hay fotos de tapas. Añade imágenes a subcarpetas de "
            f"'{DATASET_DIR}'."
        )

    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        print("No se pudo abrir la cámara.")
        return

    categoria, puntuacion = None, 0.0
    while True:
        ok, frame = camara.read()
        if not ok:
            print("No se pudo leer el fotograma de la cámara.")
            break

        frame = cv2.flip(frame, 1)
        recorte, _ = recuadro_central(frame)
        if dataset:
            categoria, puntuacion = clasificar(
                extraer_caracteristicas(recorte), dataset
            )
        else:
            categoria, puntuacion = None, 0.0

        dibujar_interfaz(
            frame,
            categoria,
            puntuacion,
            len(dataset),
            sum(len(ejemplos) for ejemplos in dataset.values()),
        )
        cv2.imshow(NOMBRE_VENTANA, frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if tecla == ord("r"):
            dataset = cargar_dataset()
            print(
                "Categorías cargadas:", ", ".join(dataset) if dataset else "ninguna"
            )

    camara.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
