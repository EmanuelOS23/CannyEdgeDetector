import numpy as np
from scipy.ndimage import convolve  
class cannyEdgeDetector:
    def __init__(self, imgs, sigma=1, kernel_size=5, weak_pixel=75, strong_pixel=255, lowthreshold=0.05, highthreshold=0.15):
        # Lista de imagens de entrada (em escala de cinza)
        self.imgs = imgs
        
        # Lista que armazenará as imagens finais (bordas detectadas)
        self.imgs_final = []

        # Variáveis intermediárias do processamento
        self.img_smoothed = None      # imagem após suavização (gaussiana)
        self.gradientMat = None       # magnitude do gradiente
        self.thetaMat = None          # direção do gradiente
        self.nonMaxImg = None         # imagem após supressão de não-máximos
        self.thresholdImg = None      # imagem após limiarização

        # Parâmetros do algoritmo
        self.weak_pixel = weak_pixel      # valor para bordas fracas
        self.strong_pixel = strong_pixel  # valor para bordas fortes
        self.sigma = sigma                # desvio padrão do filtro gaussiano
        self.kernel_size = kernel_size    # tamanho do kernel gaussiano
        self.lowThreshold = lowthreshold  # limiar baixo
        self.highThreshold = highthreshold  # limiar alto

    # =========================
    # 1. Filtro Gaussiano
    # =========================
    def gaussian_kernel(self, size, sigma):
        size = int(size) // 2
        x, y = np.mgrid[-size:size+1, -size:size+1]

        g = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))

        # 🔥 ESSENCIAL
        g = g / g.sum()

        return g

    # =========================
    # 2. Gradiente (Sobel)
    # =========================
    def sobel_filters(self, img):
        # Kernel para detectar variação horizontal
        Kx = np.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], np.float32)

        # Kernel para detectar variação vertical
        Ky = np.array([[1, 2, 1],
                       [0, 0, 0],
                       [-1, -2, -1]], np.float32)

        # Aplica convolução → calcula gradientes
        Ix = convolve(img, Kx)  # gradiente em x
        Iy = convolve(img, Ky)  # gradiente em y

        # Magnitude do gradiente (força da borda)
        G = np.hypot(Ix, Iy)
        
        # Normaliza para faixa 0–255
        G = G / G.max() * 255

        # Direção do gradiente (ângulo)
        theta = np.arctan2(Iy, Ix)

        return G, theta

    # =========================
    # 3. Supressão de não-máximos
    # =========================
    def non_max_suppression(self, img, D):
        M, N = img.shape
        
        # Cria matriz zerada para resultado
        Z = np.zeros((M, N), dtype=np.int32)

        # Converte ângulos para graus
        angle = D * 180. / np.pi
        angle[angle < 0] += 180

        # Percorre a imagem (evita bordas externas)
        for i in range(1, M - 1):
            for j in range(1, N - 1):
                
                # Pixels vizinhos para comparação
                q = 255
                r = 255

                # Verifica direção da borda e escolhe vizinhos

                # 0° (horizontal)
                if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                    q = img[i, j + 1]
                    r = img[i, j - 1]

                # 45°
                elif (22.5 <= angle[i, j] < 67.5):
                    q = img[i + 1, j - 1]
                    r = img[i - 1, j + 1]

                # 90° (vertical)
                elif (67.5 <= angle[i, j] < 112.5):
                    q = img[i + 1, j]
                    r = img[i - 1, j]

                # 135°
                elif (112.5 <= angle[i, j] < 157.5):
                    q = img[i - 1, j - 1]
                    r = img[i + 1, j + 1]

                # Mantém apenas máximos locais
                if (img[i, j] >= q) and (img[i, j] >= r):
                    Z[i, j] = img[i, j]
                else:
                    Z[i, j] = 0

        return Z

    # =========================
    # 4. Threshold duplo
    # =========================
    def threshold(self, img):
        # Define limiares com base no valor máximo
        highThreshold = img.max() * self.highThreshold
        lowThreshold = highThreshold * self.lowThreshold

        M, N = img.shape
        res = np.zeros((M, N), dtype=np.int32)

        # Define valores de pixel
        weak = np.int32(self.weak_pixel)
        strong = np.int32(self.strong_pixel)

        # Identifica pixels fortes
        strong_i, strong_j = np.where(img >= highThreshold)

        # Identifica pixels fracos
        weak_i, weak_j = np.where((img >= lowThreshold) & (img < highThreshold))

        # Marca na imagem
        res[strong_i, strong_j] = strong
        res[weak_i, weak_j] = weak

        return res

    # =========================
    # 5. Histerese
    # =========================
    def hysteresis(self, img):
        M, N = img.shape

        weak = self.weak_pixel
        strong = self.strong_pixel

        # Percorre a imagem
        for i in range(1, M - 1):
            for j in range(1, N - 1):
                
                # Se pixel é fraco
                if img[i, j] == weak:
                    
                    # Verifica se algum vizinho é forte
                    if ((img[i+1, j-1] == strong) or (img[i+1, j] == strong) or (img[i+1, j+1] == strong)
                        or (img[i, j-1] == strong) or (img[i, j+1] == strong)
                        or (img[i-1, j-1] == strong) or (img[i-1, j] == strong) or (img[i-1, j+1] == strong)):
                        
                        # Conecta à borda
                        img[i, j] = strong
                    else:
                        # Remove ruído
                        img[i, j] = 0

        return img

    # =========================
    # Pipeline completo
    # =========================
    def detect(self):
        self.imgs_final = []

        # Processa cada imagem da lista
        for img in self.imgs:
            
            # 1. Suavização (remove ruído)
            self.img_smoothed = convolve(img, self.gaussian_kernel(self.kernel_size, self.sigma))

            # 2. Gradiente (detecta bordas)
            self.gradientMat, self.thetaMat = self.sobel_filters(self.img_smoothed)

            # 3. Afinamento das bordas
            self.nonMaxImg = self.non_max_suppression(self.gradientMat, self.thetaMat)

            # 4. Classificação (forte/fraco)
            self.thresholdImg = self.threshold(self.nonMaxImg)

            # 5. Conecta bordas reais
            img_final = self.hysteresis(self.thresholdImg)

            # Armazena resultado
            self.imgs_final.append(img_final)

        return self.imgs_final