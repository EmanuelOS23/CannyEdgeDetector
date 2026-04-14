import matplotlib.pyplot as plt
from utils import utils
import canny_edge as ced

# =========================
# Função para plotar etapas
# =========================
def plot_stages(original, smoothed, gradient, nonmax, final):
    titles = [
        "Imagem Original",
        "Após Filtro Gaussiano",
        "Magnitude do Gradiente",
        "Supressão de Não-Máximos",
        "Resultado Final (Canny)"
    ]

    images = [original, smoothed, gradient, nonmax, final]

    plt.figure(figsize=(15, 5))

    for i in range(5):
        plt.subplot(1, 5, i+1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')

    plt.tight_layout()
    plt.show()


# =========================
# Programa principal
# =========================
def main():
    # Carrega imagens
    imgs = utils.load_data()

    # Processa cada imagem
    for img in imgs:
        
        # Cria detector
        detector = ced.cannyEdgeDetector(
            [img],
            sigma=1.4,
            kernel_size=5,
            lowthreshold=0.09,
            highthreshold=0.17,
            weak_pixel=100
        )

        # Executa algoritmo
        detector.detect()

        # Pega cada etapa
        original = img
        smoothed = detector.img_smoothed
        gradient = detector.gradientMat
        nonmax = detector.nonMaxImg
        final = detector.imgs_final[0]

        # Plota resultados
        plot_stages(original, smoothed, gradient, nonmax, final)


# =========================
# Executa
# =========================
if __name__ == "__main__":
    main()