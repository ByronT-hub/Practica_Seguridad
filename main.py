# main.py
from primer_factor import verificar_credenciales
from segundo_factor import verificar_rostro

def main():
    print("=== Doble Factor: contraseña + rostro ===")
    if not verificar_credenciales():
        print("\nResultado final: ❌ Error de autenticación"); return

    print("\nCredenciales correctas. Activando cámara...")
    if verificar_rostro("usuario.jpg", umbral_shape=0.030, umbral_lbph=55.0, timeout=20):
        print("\nResultado final: ✅ Autenticación exitosa")
    else:
        print("\nResultado final: ❌ Error de autenticación")

if __name__ == "__main__":
    main()
