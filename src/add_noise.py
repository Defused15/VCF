import cv2
import numpy as np
import sys

def main():
    if len(sys.argv) < 3:
        print("usage: python add_noise.py <input_image> <output_image>")
        return

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    # 1. Leer imagen
    img = cv2.imread(input_path)
    if img is None:
        print("Error al leer la imagen.")
        return

    # 2. Generar ruido gaussiano (Mean=0, Sigma=25)
    # Sigma 40 es un ruido bastante visible
    sigma = 80
    gauss = np.random.normal(0, sigma, img.shape).astype('float64')

    # 3. Añadir ruido a la imagen
    noisy_img = img.astype('float64') + gauss

    # 4. Asegurar que los valores están entre 0 y 255 (uint8)
    noisy_img = np.clip(noisy_img, 0, 255).astype('uint8')

    # 5. Guardar
    cv2.imwrite(output_path, noisy_img)
    print(f"Generada imagen con ruido (sigma={sigma}): {output_path}")

if __name__ == "__main__":
    main()
