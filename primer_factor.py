# primer_factor.py
import hashlib
try:
    import getpass
    _use_getpass = True
except Exception:
    _use_getpass = False

USUARIOS = {
    "alumno": hashlib.sha256("12345".encode()).hexdigest(),
    "byron" : hashlib.sha256("123456".encode()).hexdigest(),  # opcional para tus pruebas
}

def verificar_credenciales():
    print("=== Paso 1: Usuario y contraseña ===")
    usuario = input("Usuario: ").strip()
    password = getpass.getpass("Contraseña: ") if _use_getpass else input("Contraseña: ")
    hash_ingresado = hashlib.sha256(password.encode()).hexdigest()
    ok = (usuario in USUARIOS) and (USUARIOS[usuario] == hash_ingresado)
    print("✅ Acceso permitido" if ok else "❌ Acceso denegado")
    return ok

if __name__ == "__main__":
    verificar_credenciales()
