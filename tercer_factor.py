# tercer_factor.py
import time

patron_tiempo = [0.15, 0.10, 0.18, 0.20, 0.12]

def verificar_tecleo():
    print("Escribe la palabra clave: 'seguro'")
    tiempos = []
    for letra in "seguro":
        inicio = time.time()
        char = input(f"Presiona la tecla '{letra}': ")
        fin = time.time()
        if char != letra:
            print("❌ Error en la secuencia"); return False
        tiempos.append(fin - inicio)

    print("Tiempos de tecleo:", tiempos)
    diferencia = sum(abs(t - p) for t, p in zip(tiempos, patron_tiempo))
    if diferencia < 0.5:
        print("✅ Autenticación comportamental exitosa"); return True
    else:
        print("❌ Patrón de tecleo no coincide"); return False

if __name__ == "__main__":
    verificar_tecleo()
