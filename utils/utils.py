import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.image as mpimg
import os

def rgb2gray(rgb):
    # Verifica se os valores da imagem estão no intervalo [0, 255]
    # Se estiverem, normaliza para [0, 1]
    if rgb.max() > 1:
        rgb = rgb / 255.0

    # Separa os canais de cor (Red, Green, Blue)
    r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]

    # Aplica a fórmula de conversão para escala de cinza
    # (ponderação baseada na percepção humana)
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b

    # Retorna a imagem em escala de cinza
    return gray


def load_data(dir_name='faces_images'):    
    '''
    Carrega imagens de um diretório e converte para escala de cinza
    '''
    imgs = []  # Lista que armazenará as imagens carregadas
    
    # Percorre todos os arquivos dentro do diretório
    for filename in os.listdir(dir_name):
        path = os.path.join(dir_name, filename)

        # Verifica se o caminho é realmente um arquivo (e não pasta)
        if os.path.isfile(path):
            try:
                # Lê a imagem usando matplotlib
                img = mpimg.imread(path)

                # Verifica se a imagem tem 3 dimensões (RGB)
                # Se sim, converte para escala de cinza
                if len(img.shape) == 3:
                    img = rgb2gray(img)

                # Adiciona a imagem (já tratada) na lista
                imgs.append(img)

            except Exception as e:
                # Caso ocorra erro ao carregar alguma imagem
                print(f"Erro ao carregar {filename}: {e}")

    # Retorna a lista de imagens
    return imgs


def visualize(imgs):
    # Número total de imagens
    n = len(imgs)

    # Define número de colunas fixo
    cols = 2

    # Calcula quantas linhas serão necessárias
    rows = int(np.ceil(n / cols))

    # Cria uma figura com tamanho proporcional ao número de linhas
    plt.figure(figsize=(10, 5 * rows))

    # Percorre todas as imagens
    for i, img in enumerate(imgs):
        # Cria um subplot para cada imagem
        plt.subplot(rows, cols, i + 1)

        # Exibe a imagem em escala de cinza
        # cmap='gray' garante que será mostrada corretamente
        # vmin e vmax garantem contraste adequado (0 = preto, 1 = branco)
        plt.imshow(img, cmap='gray', vmin=0, vmax=1)

        # Define título da imagem
        plt.title(f'Imagem {i+1}')

        # Remove os eixos (fica mais limpo visualmente)
        plt.axis('off')

    # Ajusta automaticamente os espaçamentos
    plt.tight_layout()

    # Mostra todas as imagens na tela
    plt.show()