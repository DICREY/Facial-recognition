# Reconocimiento de tapas en tiempo real

Aplicación de Python que usa OpenCV para clasificar tapas según las fotos de
ejemplo que proporciones. Extrae características de color y forma de cada
imagen y las compara con la zona central de la cámara. El procesamiento se
hace localmente.

## Requisitos

- Python 3.10 o superior.
- Cámara web.
- OpenCV y NumPy:

```bash
pip install opencv-python numpy
```

## Organizar las fotos

Crea una carpeta `tapasFotos` junto a `reconocimiento.py`, con una subcarpeta
por categoría. El nombre de cada subcarpeta será el nombre mostrado al
reconocer la tapa:

```text
Facial-recognition/
├── reconocimiento.py
└── tapasFotos/
    ├── tapaRoja/
    │   ├── foto1.jpg
    │   └── foto2.jpg
    ├── tapaNegra/
    │   └── foto1.png
    └── tapaAzul/
        └── foto1.jpg
```

Se aceptan imágenes JPG, JPEG, PNG, BMP y WEBP. Para mejores resultados,
incluye varias fotos por categoría, con la tapa centrada, bien iluminada y
sobre un fondo sencillo. Procura que las fotos se parezcan a lo que verá la
cámara y coloca una tapa dentro del recuadro central.

## Ejecutar

```bash
python reconocimiento.py
```

La interfaz muestra la categoría más parecida con un nombre legible (por
ejemplo, `tapaRoja` aparece como “Tapa roja”), un indicador del color de esa
categoría y el parecido con las fotos de ejemplo. Ese porcentaje es una
similitud, no una probabilidad. El recuadro central también toma el color de
la categoría. Centra la tapa dentro del recuadro; pulsa `R` para recargar las
fotos o `Q`/`ESC` para salir.

## Controles

| Tecla | Acción |
| :---: | ------ |
| `R` | Recargar las fotos de `tapasFotos` |
| `Q` o `ESC` | Cerrar la aplicación |
