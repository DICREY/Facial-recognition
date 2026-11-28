"""
Reconocimiento facial en tiempo real con OpenCV (YuNet + SFace).

Instalación:
    pip install opencv-python numpy

Los modelos (~40 MB en total) se descargan automáticamente la primera vez.

Controles:
    r -> registrar a la persona que está frente a la cámara (pide el nombre en la terminal)
    b -> borrar a una persona registrada (pide el nombre en la terminal)
    q o ESC -> salir
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # necesario en Wayland con opencv-python

import json
import urllib.request

import cv2
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))

MODELOS = {
    "yunet": (
        os.path.join(DIR, "face_detection_yunet_2023mar.onnx"),
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    "sface": (
        os.path.join(DIR, "face_recognition_sface_2021dec.onnx"),
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ),
}

DB_PATH = os.path.join(DIR, "registered_faces.json")

UMBRAL = 0.363          # similitud coseno recomendada por OpenCV para SFace
MUESTRAS_REGISTRO = 15  # fotogramas que se capturan al registrar a alguien
CADA_N_FRAMES = 3       # separación entre muestras


def descargar_modelos():
    for ruta, url in MODELOS.values():
        if not os.path.exists(ruta):
            print(f"Descargando {os.path.basename(ruta)} ...")
            urllib.request.urlretrieve(url, ruta)


def cargar_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "r", encoding="utf-8") as f:
            return {n: np.array(v, dtype=np.float32) for n, v in json.load(f).items()}
    return {}


def guardar_db(db):
    with open(DB_PATH, "w", encoding="utf-8") as f:
        json.dump({n: v.tolist() for n, v in db.items()}, f)


def normalizar(v):
    v = v.flatten().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def identificar(feat, db):
    """Devuelve (nombre, similitud) de la persona más parecida o (None, mejor_score)."""
    mejor_nombre, mejor_score = None, -1.0
    for nombre, ref in db.items():
        score = float(np.dot(feat, ref))
        if score > mejor_score:
            mejor_nombre, mejor_score = nombre, score
    if mejor_score >= UMBRAL:
        return mejor_nombre, mejor_score
    return None, mejor_score


def main():
    descargar_modelos()

    detector = cv2.FaceDetectorYN.create(
        MODELOS["yunet"][0], "", (320, 320),
        score_threshold=0.7, nms_threshold=0.3, top_k=5000,
    )
    reconocedor = cv2.FaceRecognizerSF.create(MODELOS["sface"][0], "")

    db = cargar_db()
    print("Personas registradas:", list(db.keys()) or "ninguna")

    cap = cv2.VideoCapture(0)  # cambia a 1, 2... si tienes varias cámaras
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return

    registro = None  # {"nombre": str, "muestras": [vectores]} mientras se registra
    contador = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer el fotograma de la cámara.")
            break

        frame = cv2.flip(frame, 1)
        alto, ancho = frame.shape[:2]
        detector.setInputSize((ancho, alto))
        _, caras = detector.detect(frame)

        if caras is not None:
            # Cara más grande (la persona que está frente a la cámara)
            principal = max(caras, key=lambda c: c[2] * c[3])

            for cara in caras:
                x, y, w, h = cara[:4].astype(int)
                alineada = reconocedor.alignCrop(frame, cara)
                feat = normalizar(reconocedor.feature(alineada))

                nombre, score = identificar(feat, db)
                if nombre:
                    color, texto = (0, 255, 0), f"{nombre} ({score * 100:.0f}%)"
                else:
                    color, texto = (0, 0, 255), "Desconocido"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, texto, (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # Puntos clave: ojos, nariz y comisuras de la boca
                for i in range(5):
                    px, py = cara[4 + 2 * i: 6 + 2 * i].astype(int)
                    cv2.circle(frame, (px, py), 3, (255, 200, 0), -1)

            # Captura de muestras durante el registro
            if registro is not None:
                contador += 1
                if contador % CADA_N_FRAMES == 0:
                    alineada = reconocedor.alignCrop(frame, principal)
                    registro["muestras"].append(
                        normalizar(reconocedor.feature(alineada)))

                if len(registro["muestras"]) >= MUESTRAS_REGISTRO:
                    promedio = normalizar(np.mean(registro["muestras"], axis=0))
                    db[registro["nombre"]] = promedio
                    guardar_db(db)
                    print(f"'{registro['nombre']}' registrado correctamente.")
                    registro = None

        if registro is not None:
            progreso = len(registro["muestras"])
            cv2.putText(
                frame,
                f"Registrando {registro['nombre']}: {progreso}/{MUESTRAS_REGISTRO}"
                " (mira a la camara)",
                (10, alto - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "r: registrar | b: borrar | q: salir",
                        (10, alto - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 0), 2)

        cv2.imshow("Reconocimiento facial", frame)
        tecla = cv2.waitKey(1) & 0xFF

        if tecla in (ord("q"), 27):
            break
        elif tecla == ord("r") and registro is None:
            nombre = input("Nombre de la persona a registrar: ").strip()
            if nombre:
                registro = {"nombre": nombre, "muestras": []}
                contador = 0
        elif tecla == ord("b"):
            nombre = input("Nombre de la persona a borrar: ").strip()
            if db.pop(nombre, None) is not None:
                guardar_db(db)
                print(f"'{nombre}' eliminado.")
            else:
                print(f"No existe '{nombre}'.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()