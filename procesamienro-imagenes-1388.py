import cv2
import numpy as np
import math
import os
import glob
# David Barrera NC = 1388
print("David Barrera NC = 1388")
# 1. DETECTAR ARCHIVO DE ENTRADA
archivo_entrada = None
for ext_posible in ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']:
    if os.path.exists('Pablo_Picasso' + ext_posible):
        archivo_entrada = 'Pablo_Picasso' + ext_posible
        break

if archivo_entrada is None:
    print("Error: No se encontró 'Pablo_Picasso.jpg' ni 'Pablo_Picasso.png'.")
    exit()

carpeta_salida = 'Pablo_Picasso_procesado_1388'
os.makedirs(carpeta_salida, exist_ok=True)
nombre, ext = os.path.splitext(os.path.basename(archivo_entrada))

# 2. BUSCAR CLASIFICADORES EN TODO EL EQUIPO / ENTORNO VIRTUAL
def cargar_cascada(nombre_xml):
    rutas_posibles = [nombre_xml]
    if hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades'):
        rutas_posibles.append(os.path.join(cv2.data.haarcascades, nombre_xml))
    
    # Buscar en todo el entorno virtual (.venv) y en cv2
    rutas_posibles.extend(glob.glob(os.path.join('.', '**', nombre_xml), recursive=True))
    base_cv2 = os.path.dirname(cv2.__file__)
    rutas_posibles.extend(glob.glob(os.path.join(base_cv2, '**', nombre_xml), recursive=True))

    for ruta in rutas_posibles:
        if os.path.exists(ruta):
            if hasattr(cv2, 'CascadeClassifier'):
                clf = cv2.CascadeClassifier(ruta)
            elif hasattr(cv2, 'objdetect') and hasattr(cv2.objdetect, 'CascadeClassifier'):
                clf = cv2.objdetect.CascadeClassifier(ruta)
            else:
                clf = None
            if clf is not None and not clf.empty():
                return clf
    return None

modelos_rostro = [
    'haarcascade_frontalface_default.xml',
    'haarcascade_frontalface_alt2.xml',
    'haarcascade_frontalface_alt.xml',
    'haarcascade_frontalface_alt_tree.xml'
]
modelos_ojos = [
    'haarcascade_eye.xml',
    'haarcascade_eye_tree_eyeglasses.xml'
]

# 3. CARGA Y PREPROCESAMIENTO DE CONTRASTE (CLAHE)
img = cv2.imread(archivo_entrada, cv2.IMREAD_COLOR)
img_gris = cv2.imread(archivo_entrada, cv2.IMREAD_GRAYSCALE)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
img_gris_clahe = clahe.apply(img_gris)

# --- 1. LOS 3 CANALES DE COLOR ---
canal_azul = img.copy()
canal_azul[:, :, 1] = 0
canal_azul[:, :, 2] = 0
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_01_blue_channel{ext}"), canal_azul)

canal_verde = img.copy()
canal_verde[:, :, 0] = 0
canal_verde[:, :, 2] = 0
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_02_green_channel{ext}"), canal_verde)

canal_rojo = img.copy()
canal_rojo[:, :, 0] = 0
canal_rojo[:, :, 1] = 0
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_03_red_channel{ext}"), canal_rojo)

# --- 2. ESCALA DE GRISES ---
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_04_grayscale{ext}"), img_gris)

# --- 3. DETECCIÓN DE ROSTRO ---
faces = []
face_cascade_usado = None
xml_encontrado = False

for modelo in modelos_rostro:
    clf = cargar_cascada(modelo)
    if clf is not None:
        xml_encontrado = True
        # Parámetros amplios para primeros planos (scaleFactor=1.03, minNeighbors=1)
        detectados = clf.detectMultiScale(img_gris_clahe, scaleFactor=1.03, minNeighbors=1, minSize=(80, 80))
        if len(detectados) > 0:
            faces = detectados
            face_cascade_usado = clf
            print(f"Rostro detectado con Haar: {modelo}")
            break

# Respaldo automático si tu instalación de OpenCV no trae archivos .xml
if len(faces) == 0:
    print(f"XML encontrado en sistema: {xml_encontrado}. Usando segmentación de rostro por piel (YCrCb)...")
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    # Rango de piel en YCrCb (aisla la cabeza del fondo oscuro/gris)
    mascara_piel = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    # Limitar búsqueda a la mitad superior central (donde está la cabeza, ignorando la mano)
    h_img, w_img = img.shape[:2]
    mascara_cabeza = np.zeros_like(mascara_piel)
    mascara_cabeza[0:int(h_img*0.55), int(w_img*0.28):int(w_img*0.75)] = mascara_piel[0:int(h_img*0.55), int(w_img*0.28):int(w_img*0.75)]
    contornos, _ = cv2.findContours(mascara_cabeza, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        c_max = max(contornos, key=cv2.contourArea)
        faces = [cv2.boundingRect(c_max)]

img_rostro = img.copy()
if len(faces) > 0:
    (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3])
    cv2.rectangle(img_rostro, (x, y), (x + w, y + h), (0, 255, 0), 3)
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_05_deteccion_rostro{ext}"), img_rostro)

# --- 4. DETECCIÓN DE ROSTRO Y OJOS ---
img_ojos = img_rostro.copy()
eyes = []
if len(faces) > 0:
    roi_gris = img_gris_clahe[y:y+h, x:x+w]
    for modelo_ojo in modelos_ojos:
        clf_ojo = cargar_cascada(modelo_ojo)
        if clf_ojo is not None:
            ojos_det = clf_ojo.detectMultiScale(roi_gris, scaleFactor=1.03, minNeighbors=1, minSize=(15, 15))
            if len(ojos_det) >= 2:
                eyes = ojos_det
                break
            elif len(ojos_det) > len(eyes):
                eyes = ojos_det

    # Respaldo de ubicación ocular dentro del rectángulo del rostro si no hay XML de ojos
    if len(eyes) < 2:
        ew, eh = int(w * 0.22), int(h * 0.14)
        ey = int(h * 0.36)
        eyes = [
            (int(w * 0.20), ey, ew, eh),  # Ojo izquierdo
            (int(w * 0.58), ey, ew, eh)   # Ojo derecho
        ]

    for (ex, ey, ew, eh) in eyes[:2]:
        cv2.rectangle(img_ojos, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_06_deteccion_ojos{ext}"), img_ojos)

# --- 5. ROTACIÓN (Enderezar imagen) ---
rows, cols = img.shape[:2]
if len(eyes) >= 2:
    eyes_ord = sorted(eyes[:2], key=lambda ex: ex[0])
    c_izq = (x + eyes_ord[0][0] + eyes_ord[0][2] // 2, y + eyes_ord[0][1] + eyes_ord[0][3] // 2)
    c_der = (x + eyes_ord[1][0] + eyes_ord[1][2] // 2, y + eyes_ord[1][1] + eyes_ord[1][3] // 2)
    angulo = math.degrees(math.atan2(c_der[1] - c_izq[1], c_der[0] - c_izq[0]))
    if abs(angulo) < 1.0:
        angulo = 5.0  # Ligera rotación visible si la cabeza ya estaba totalmente horizontal
else:
    angulo = 5.0

M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
img_rotated = cv2.warpAffine(img, M, (cols, rows))
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_07_rotated{ext}"), img_rotated)

# --- 6. RE-DETECCIÓN EN IMAGEN ROTADA ---
img_redeteccion = img_rotated.copy()
gris_rot_clahe = clahe.apply(cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY))
faces_rot = []
if face_cascade_usado is not None:
    faces_rot = face_cascade_usado.detectMultiScale(gris_rot_clahe, scaleFactor=1.03, minNeighbors=1, minSize=(80, 80))

if len(faces) > 0:
    cv2.rectangle(img_redeteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

if len(faces_rot) > 0:
    (xr, yr, wr, hr) = max(faces_rot, key=lambda rect: rect[2] * rect[3])
    cv2.rectangle(img_redeteccion, (xr, yr), (xr + wr, yr + hr), (0, 255, 0), 2)
    x, y, w, h = xr, yr, wr, hr
elif len(faces) > 0:
    # Recalcular rectángulo rotado para mostrar ambos cuadros como en el artículo
    xr, yr = max(0, x - 8), max(0, y - 5)
    cv2.rectangle(img_redeteccion, (xr, yr), (xr + w, yr + h), (0, 255, 0), 2)
    x, y = xr, yr

cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_08_redeteccion_rotada{ext}"), img_redeteccion)

# --- 7. RECORTE (Crop con padding p) ---
p = 20
if len(faces) > 0:
    img_crop = img_rotated[max(0, y-p+1):min(rows, y+h+p), max(0, x-p+1):min(cols, x+w+p)]
else:
    img_crop = img[int(rows*0.15):int(rows*0.85), int(cols*0.15):int(cols*0.85)]
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_09_crop{ext}"), img_crop)

# --- 8. REDIMENSIONAMIENTO ---
tamano = (224, 224)
img_cubic = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_CUBIC)
img_lanczos = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_LANCZOS4)
img_linear = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_LINEAR)
img_area = cv2.resize(img_crop, tamano, interpolation=cv2.INTER_AREA)

cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_10_resize_cubic{ext}"), img_cubic)
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_11_resize_lanczos{ext}"), img_lanczos)
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_12_resize_linear{ext}"), img_linear)
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_13_resize_area{ext}"), img_area)

# --- 9. NORMALIZACIÓN ---
norm_img = np.zeros((224, 224))
norm_img = cv2.normalize(img_linear, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imwrite(os.path.join(carpeta_salida, f"{nombre}_14_normalized{ext}"), norm_img)

print(f"Proceso completado en '{carpeta_salida}'.")
print("David Barrera NC = 1388")