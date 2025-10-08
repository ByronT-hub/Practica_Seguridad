# segundo_factor.py
import cv2
import time
import numpy as np
import mediapipe as mp

# ---------- Cámara ----------
def _abrir_camara():
    for idx in [0, 1, 2, 3]:
        cam = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cam.isOpened():
            ok, _ = cam.read()
            if ok:
                print(f"📷 Cámara abierta en índice {idx}")
                return cam
        if cam:
            cam.release()
    raise RuntimeError("No se pudo abrir la cámara. Verifica DroidCam/Iriun.")

# ---------- Landmarks con MediaPipe ----------
def _landmarks(img_bgr, face_mesh):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    if not res.multi_face_landmarks:
        return None
    return np.array([(lm.x, lm.y, lm.z) for lm in res.multi_face_landmarks[0].landmark], dtype=np.float32)

# ROI (recorte de rostro) usando landmarks (en píxeles)
def _roi_from_landmarks(img_bgr, lm, margin=0.18, size=200):
    h, w = img_bgr.shape[:2]
    xs = (lm[:, 0] * w).astype(int)
    ys = (lm[:, 1] * h).astype(int)
    x1, x2 = np.clip(xs.min(), 0, w - 1), np.clip(xs.max(), 0, w - 1)
    y1, y2 = np.clip(ys.min(), 0, h - 1), np.clip(ys.max(), 0, h - 1)
    dx = int((x2 - x1) * margin)
    dy = int((y2 - y1) * margin)
    x1 = max(0, x1 - dx); x2 = min(w - 1, x2 + dx)
    y1 = max(0, y1 - dy); y2 = min(h - 1, y2 + dy)
    face = img_bgr[y1:y2, x1:x2]
    if face.size == 0:
        return None
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size))

# ---------- Distancia con alineación (Procrustes/Kabsch) ----------
def _procrustes_distance(A, B):
    if A is None or B is None or len(A) != len(B):
        return 1e9
    A = A.copy(); B = B.copy()
    A -= A.mean(axis=0, keepdims=True)
    B -= B.mean(axis=0, keepdims=True)
    nA = np.linalg.norm(A); nB = np.linalg.norm(B)
    if nA == 0 or nB == 0:
        return 1e9
    A /= nA; B /= nB
    H = B.T @ A
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt
    B_al = B @ R
    return float(np.linalg.norm(A - B_al) / np.sqrt(A.shape[0]))

def verificar_rostro(
    ruta_referencia="usuario.jpg",
    umbral_shape=0.030,      # forma (más bajo = más estricto)
    umbral_lbph=55.0,        # textura LBPH (más bajo = más estricto)
    timeout=20,              # tiempo total máximo
    no_face_grace=8,         # sin rostro por >8s => falla por "no rostro"
    fail_fast_seconds=5      # rostro presente pero NO MATCH por >5s => falla por "no coincide"
):
    print("\n=== Paso 2: Reconocimiento facial (forma + textura) ===")
    mpfm = mp.solutions.face_mesh
    ref_fm  = mpfm.FaceMesh(static_image_mode=True,  max_num_faces=1, refine_landmarks=True)
    live_fm = mpfm.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

    # Referencia
    ref_bgr = cv2.imread(ruta_referencia)
    if ref_bgr is None:
        raise FileNotFoundError(f"No se encontró {ruta_referencia}")
    lm_ref = _landmarks(ref_bgr, ref_fm)
    if lm_ref is None:
        raise RuntimeError("No se detectó rostro en la imagen de referencia (usuario.jpg).")

    # Entrenamiento LBPH con la referencia
    roi_ref = _roi_from_landmarks(ref_bgr, lm_ref)
    if roi_ref is None:
        raise RuntimeError("No se pudo recortar el rostro en la referencia.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train([roi_ref], np.array([1]))

    cam = _abrir_camara()
    t0 = time.time()
    best_shape = 1e9
    best_conf  = 1e9
    exito = False
    reason = "timeout"        # match | no_face | nonmatch | timeout
    no_face_start = None
    nonmatch_start = None

    print("Mira a la cámara. (Luz frontal, cara centrada). ESC para salir.")
    while True:
        ok, frame = cam.read()
        if not ok: break

        lm_live = _landmarks(frame, live_fm)
        now = time.time()

        if lm_live is None:
            # --- No hay rostro ---
            if no_face_start is None:
                no_face_start = now
            remaining = max(0.0, no_face_grace - (now - no_face_start))
            cv2.putText(frame, f"No se detecta rostro (restan {remaining:.1f}s)",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            nonmatch_start = None
            if now - no_face_start > no_face_grace:
                reason = "no_face"; break

        else:
            # --- Hay rostro, pero ¿coincide? ---
            no_face_start = None

            dist_shape = _procrustes_distance(lm_ref, lm_live)
            best_shape = min(best_shape, dist_shape)

            roi_live = _roi_from_landmarks(frame, lm_live)
            if roi_live is not None:
                label, conf = recognizer.predict(roi_live)  # menor = mejor
                best_conf = min(best_conf, conf)
            else:
                conf = 1e9

            ok_shape = dist_shape < umbral_shape
            ok_lbph  = conf       < umbral_lbph
            exito_frame = ok_shape and ok_lbph

            if exito_frame:
                exito = True; reason = "match"
                cv2.putText(frame, "MATCH: Rostro verificado", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
                cv2.imshow("Reconocimiento facial", frame)
                cv2.waitKey(700)
                break
            else:
                # Contador de "rostro no coincide"
                if nonmatch_start is None:
                    nonmatch_start = now
                remaining = max(0.0, fail_fast_seconds - (now - nonmatch_start))
                text = (f"Rostro NO coincide (restan {remaining:.1f}s) | "
                        f"shape={dist_shape:.4f} (best={best_shape:.4f}) | "
                        f"lbph={conf:.1f} (best={best_conf:.1f})")
                cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                if now - nonmatch_start > fail_fast_seconds:
                    reason = "nonmatch"; break

        cv2.imshow("Reconocimiento facial", frame)
        if (cv2.waitKey(1) & 0xFF) == 27: break
        if time.time() - t0 > timeout:
            reason = "timeout"; break

    cam.release()
    cv2.destroyAllWindows()

    if exito:
        print(f"✅ Autenticación biométrica exitosa (best_shape={best_shape:.4f}, best_lbph={best_conf:.1f})")
        return True
    else:
        if reason == "no_face":
            print("❌ Error de autenticación: no se detectó rostro por demasiado tiempo.")
        elif reason == "nonmatch":
            print("❌ Error de autenticación: rostro NO coincide con la referencia.")
        else:
            print("❌ Error de autenticación: tiempo agotado.")
        print(f"(best_shape={best_shape:.4f}, best_lbph={best_conf:.1f}, umbrales: shape<{umbral_shape}, lbph<{umbral_lbph})")
        return False

if __name__ == "__main__":
    verificar_rostro("usuario.jpg")
