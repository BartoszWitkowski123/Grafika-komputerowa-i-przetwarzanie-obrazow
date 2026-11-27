import cv2
import matplotlib.pyplot as plt
import numpy as np

#wczytanie obrazu lokalnie
img_bgr = cv2.imread(r"C:\Users\barto\Desktop\Lemon.jpg")
if img_bgr is None:
  raise FileNotFoundError(
      "plik nieznaleziony"
  )

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


plt.figure(figsize=(6, 6))
plt.imshow(img_rgb)
plt.title("przed zmianami")
plt.axis("off")
plt.show()

#rozmiar 50% oraz grayscale
height, width = img_bgr.shape[:2]
new_width = int(width * 0.5)
new_height = int(height * 0.5)

img_resized = cv2.resize(
    img_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA
)
img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

# obrót 90 stopnii
img_rotated = cv2.rotate(img_gray, cv2.ROTATE_90_CLOCKWISE)


plt.figure(figsize=(6, 6))
plt.imshow(img_rotated, cmap="gray")
plt.title("50% grayscale obrocone o 90 stopnii")
plt.axis("off")
plt.show()

#macierze 
print("macierz wysokosc x szerokosc", img_rotated.shape)
print("typ danych:", img_rotated.dtype)
print("fragment macierzy:")
print(img_rotated[:10, :10])
