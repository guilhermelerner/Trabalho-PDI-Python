import cv2
import numpy as np
import matplotlib.pyplot as plt
from playsound import playsound
import time

# --- Constantes ---
VIDEO_LOCAL = "video_pica_pau.mp4" 
CAMINHO_MUSICA = "sinal_escolar.mp3"
TEMPLATE_PICA_PAU = "pica_pau_template.png" 


# --- Funcoes (Requisito 2) ---

def carregar_imagem():
    """Requisito 2a: Carregar imagem de arquivo."""
    caminho = input("Digite o caminho para a imagem: ")
    img = cv2.imread(caminho)
    if img is None:
        print("Erro: Imagem nao encontrada.")
        return None
    print("Imagem carregada.")
    cv2.imshow("Imagem Original", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return img

def acessar_camera():
    """Requisito 2b: Acessar camera em tempo real."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: Nao foi possivel abrir a camera.")
        return

    print("Pressione 'q' para sair da visualizacao da camera.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro: Nao foi possivel capturar o frame.")
            break
        
        cv2.imshow("Camera em Tempo Real", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

# --- Funcoes de Conversao (Requisito 3) ---

def aplicar_grayscale(img):
    """3a: Conversao para niveis de cinza."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def aplicar_negativo(img):
    """3b: Conversao para negativo."""
    return cv2.bitwise_not(img)

def aplicar_otsu(img):
    """3c: Limiarizacao automatica de Otsu."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    _, img_binaria = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return img_binaria

# --- Funcoes de Operacoes (Requisito 4) ---

def aplicar_suavizacao_media(img):
    """4a: Filtro de suavizacao pela media (Kernel 5x5)."""
    return cv2.blur(img, (5, 5))

def aplicar_suavizacao_mediana(img):
    """4a: Filtro de suavizacao pela mediana (Kernel 5)."""
    return cv2.medianBlur(img, 5)

def aplicar_canny(img):
    """4b: Detector de bordas de Canny."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(img, 100, 200)

def aplicar_morfologia(img, operacao):
    """4c: Erosao, Dilatacao, Abertura, Fechamento."""
    kernel = np.ones((5, 5), np.uint8)
    
    if operacao == 'erosao':
        return cv2.erode(img, kernel, iterations=1)
    elif operacao == 'dilatacao':
        return cv2.dilate(img, kernel, iterations=1)
    elif operacao == 'abertura':
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    elif operacao == 'fechamento':
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

# --- Funcoes de Operacoes em Imagens (Requisito 5) ---

def calcular_histograma(img):
    """5a: Histograma."""
    if len(img.shape) == 2: # Grayscale
        plt.hist(img.ravel(), 256, [0, 256])
        plt.title('Histograma (Niveis de Cinza)')
    else: # Colorida
        color = ('b', 'g', 'r')
        for i, col in enumerate(color):
            hist = cv2.calcHist([img], [i], None, [256], [0, 256])
            plt.plot(hist, color=col)
            plt.xlim([0, 256])
        plt.title('Histograma (Cores)')
    
    plt.show()

def calcular_propriedades_binarias(img_binaria):
    """5b: Calculo de area, perimetro e diametro."""
    contours, _ = cv2.findContours(img_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Encontrados {len(contours)} objetos (via findContours).")
    
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        perimetro = cv2.arcLength(cnt, True)
        diametro = np.sqrt(4 * area / np.pi)
        
        print(f"--- Objeto {i+1} ---")
        print(f"  Area: {area:.2f} pixels")
        print(f"  Perimetro: {perimetro:.2f} pixels")
        print(f"  Diametro Equivalente: {diametro:.2f} pixels")

def contagem_objetos_regiao(img_binaria):
    """5c: Contagem de objetos com crescimento de regiao (manual)."""
    img = img_binaria.copy()
    altura, largura = img.shape
    visitado = np.zeros((altura, largura), dtype=np.uint8)
    contagem_objetos = 0
    pilha = []
    
    for y in range(altura):
        for x in range(largura):
            if img[y, x] == 255 and visitado[y, x] == 0:
                contagem_objetos += 1
                pilha.append((y, x))
                visitado[y, x] = contagem_objetos
                
                while pilha:
                    py, px = pilha.pop()
                    
                    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        ny, nx = py + dy, px + dx
                        
                        if 0 <= ny < altura and 0 <= nx < largura:
                            if img[ny, nx] == 255 and visitado[ny, nx] == 0:
                                visitado[ny, nx] = contagem_objetos
                                pilha.append((ny, nx))
                                
    print(f"Contagem de objetos (crescimento de regiao): {contagem_objetos}")
    
    if contagem_objetos > 0:
        img_colorida = np.zeros((altura, largura, 3), dtype=np.uint8)
        cores = np.random.randint(50, 256, (contagem_objetos + 1, 3))
        cores[0] = [0, 0, 0]
        
        for i in range(1, contagem_objetos + 1):
            img_colorida[visitado == i] = cores[i]
            
        cv2.imshow("Objetos Contados (Crescimento de Regiao)", img_colorida)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# --- FUNCOES DE VIDEO (REQUISITO 6) ---

# --- FUNCAO 16 (RASTREAMENTO)  ---
def rastreamento_objeto_video(video_path):
    """6a: Rastreamento de objeto (usando tracker CSRT) no video local."""
    
    # Abre o video local
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erro: Nao foi possivel abrir o video local: {video_path}")
        return
    
    try:
        tracker = cv2.TrackerCSRT_create()
    except AttributeError:
        print("\n--- ERRO FATAL ---")
        print("Voce nao instalou o pacote 'opencv-contrib-python'.")
        print("Feche o script, rode os comandos:")
        print("1. pip uninstall opencv-python")
        print("2. pip install opencv-contrib-python")
        print("Depois tente novamente.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Erro ao ler o primeiro frame do video.")
        cap.release()
        return

    print("Selecione o objeto a ser rastreado e pressione ENTER ou ESPACO.")
    bbox = cv2.selectROI("Rastreamento", frame, False)
    
    try:
        tracker.init(frame, bbox)
    except Exception as e:
        print(f"Erro ao inicializar o tracker: {e}")
        print("Provavelmente voce nao selecionou uma caixa valida (0x0). Tente novamente.")
        cap.release()
        cv2.destroyAllWindows()
        return
    
    print("Iniciando rastreamento... Pressione 'q' para sair ou 'r' para re-selecionar.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fim do video ou erro de leitura.")
            break
            
        success, bbox = tracker.update(frame)
        
        if success:
            (x, y, w, h) = [int(v) for v in bbox]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2, 1)
        else:
            cv2.putText(frame, "Falha no Rastreamento", (100, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        cv2.imshow("Rastreamento (Video Local)", frame)

        key = cv2.waitKey(30) & 0xFF 
        if key == ord('q'):
            break
        elif key == ord('r'):
            
            bbox_new = cv2.selectROI("Rastreamento", frame, False)
            tracker = cv2.TrackerCSRT_create() 
            tracker.init(frame, bbox_new) 
            
    cap.release()
    cv2.destroyAllWindows()


# --- FUNCAO 17 (DETECCAO) Metodo Hibrido ---
def deteccao_com_som(video_path, musica_path, template_path):
    """
    6b: Tocar musica quando o Pica-Pau aparecer, usando 
    Metodo Hibrido: Cor + Forma + Verificacao por Template.
    """
    
    # --- Passo 1: Carregar o Gabarito ---
    try:
        template = cv2.imread(template_path)
        if template is None:
            print(f"Erro Fatal: Nao foi possivel carregar o gabarito: {template_path}")
            print("Certifique-se de que voce criou o arquivo 'pica_pau_template.png' (PEQUENO) e ele esta na pasta correta.")
            return
        
        tW, tH = (60, 80) # Tamanho padrao para o qual vamos redimensionar
        template_padrao = cv2.resize(template, (tW, tH))
        print(f"Gabarito '{template_path}' carregado e padronizado para {tW}x{tH}.")

    except Exception as e:
        print(f"Erro ao carregar o gabarito: {e}")
        return

    # --- Passo 2: Abrir o video ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erro: Nao foi possivel abrir o video local: {video_path}")
        return
        
    MUSICA = musica_path
    
    # --- Passo 3: Definir ranges de cor e filtros ---
    lower_red_1 = np.array([0, 150, 100])
    upper_red_1 = np.array([10, 255, 255])
    lower_red_2 = np.array([170, 150, 100])
    upper_red_2 = np.array([180, 255, 255])
    kernel = np.ones((5,5), np.uint8)
    AREA_MIN = 800
    AREA_MAX = 4000
    ASPECT_RATIO_MIN = 1.1
    ASPECT_RATIO_MAX = 2.5
    LIMIAR_TEMPLATE = 0.60 

    # --- Passo 4: Variaveis de controle de som ---
    tocando = False
    ultimo_play = 0
    COOLDOWN_SEGUNDOS = 5 

    print(f"Procurando por Pica-Pau (Metodo Hibrido)... Pressione 'q' para sair.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fim do video.")
            break
            
        # --- FILTRO 1: COR ---
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
        mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        mask = mask1 + mask2
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        objeto_detectado = False
        
        for cnt in contours:
            # --- FILTRO 2: AREA E FORMA ---
            area = cv2.contourArea(cnt)
            if area < AREA_MIN or area > AREA_MAX:
                continue 
            
            (x, y, w, h) = cv2.boundingRect(cnt)
            if w == 0 or h == 0: continue 
            aspect_ratio = float(h) / float(w)
            if aspect_ratio < ASPECT_RATIO_MIN or aspect_ratio > ASPECT_RATIO_MAX:
                continue 

            # --- FILTRO 3: VERIFICACAO COM TEMPLATE ---
            regiao_candidata = frame[y:y+h, x:x+w]
            regiao_padronizada = cv2.resize(regiao_candidata, (tW, tH))
            res = cv2.matchTemplate(regiao_padronizada, template_padrao, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            
            if max_val < LIMIAR_TEMPLATE:
                continue 
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Pica-Pau Encontrado!", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            objeto_detectado = True
            break 
            
        cv2.imshow("Deteccao de Pica-Pau (Metodo Hibrido)", frame)
        
        
        tempo_atual = time.time()
        
        if objeto_detectado and not tocando and (tempo_atual - ultimo_play > COOLDOWN_SEGUNDOS):
            print("Objeto Detectado! Tocando musica...")
            try:
                playsound(MUSICA, block=False)
                tocando = True
                ultimo_play = tempo_atual
            except Exception as e:
                print(f"Erro ao tocar musica: {e}. Verifique se o arquivo '{MUSICA}' esta na pasta.")
        
        if not objeto_detectado:
            tocando = False

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()


# --- Interface Principal (CLI) ---

def menu_principal():
    """Requisito 1: Interface Interativa (CLI)."""
    
    img = None
    
    while True:
        print("\n--- Menu Principal: Processamento Digital de Imagens ---")
        print("1. Carregar Imagem (Arquivo)")
        print("2. Acessar Camera (Tempo Real)")
        print("\n--- Operacoes em Imagem Carregada ---")
        print("3. Converter para Grayscale")
        print("4. Converter para Negativo")
        print("5. Binarizacao (Otsu)")
        print("6. Suavizacao (Media)")
        print("7. Suavizacao (Mediana)")
        print("8. Detector de Bordas (Canny)")
        print("9. Morfologia: Erosao")
        print("10. Morfologia: Dilatacao")
        print("11. Morfologia: Abertura")
        print("12. Morfologia: Fechamento")
        print("13. Mostrar Histograma")
        print("14. Calcular Propriedades (Area, Perimetro)")
        print("15. Contagem de Objetos (Crescimento de Regiao)")
        print("\n--- Operacoes de Video (Local) ---") 
        print("16. Rastreamento de Objeto (Tracker)") 
        print("17. Deteccao de Pica-Pau com Som")
        print("0. Sair")
        
        escolha = input("Escolha uma opcao: ")
        
        if escolha == '1':
            img = carregar_imagem()
        elif escolha == '2':
            acessar_camera()
        
        elif escolha in [str(i) for i in range(3, 16)]:
            if img is None:
                print("Erro: Nenhuma imagem carregada. Use a opcao '1' primeiro.")
                continue
                
            print("Processando...")
            try:
                if escolha == '3':
                    resultado = aplicar_grayscale(img)
                    cv2.imshow("Resultado: Grayscale", resultado)
                elif escolha == '4':
                    resultado = aplicar_negativo(img)
                    cv2.imshow("Resultado: Negativo", resultado)
                elif escolha == '5':
                    resultado = aplicar_otsu(img)
                    cv2.imshow("Resultado: Otsu", resultado)
                elif escolha == '6':
                    resultado = aplicar_suavizacao_media(img)
                    cv2.imshow("Resultado: Suavizacao Media", resultado)
                elif escolha == '7':
                    resultado = aplicar_suavizacao_mediana(img)
                    cv2.imshow("Resultado: Suavizacao Mediana", resultado)
                elif escolha == '8':
                    resultado = aplicar_canny(img)
                    cv2.imshow("Resultado: Canny", resultado)
                elif escolha == '9':
                    resultado = aplicar_morfologia(img, 'erosao')
                    cv2.imshow("Resultado: Erosao", resultado)
                elif escolha == '10':
                    resultado = aplicar_morfologia(img, 'dilatacao')
                    cv2.imshow("Resultado: Dilatacao", resultado)
                elif escolha == '11':
                    resultado = aplicar_morfologia(img, 'abertura')
                    cv2.imshow("Resultado: Abertura", resultado)
                elif escolha == '12':
                    resultado = aplicar_morfologia(img, 'fechamento')
                    cv2.imshow("Resultado: Fechamento", resultado)
                elif escolha == '13':
                    calcular_histograma(img)
                    continue 
                elif escolha == '14':
                    img_bin = aplicar_otsu(img)
                    calcular_propriedades_binarias(img_bin)
                    continue
                elif escolha == '15':
                    img_bin = aplicar_otsu(img)
                    contagem_objetos_regiao(img_bin)
                    continue
                
                print("Pressione qualquer tecla na janela da imagem para fechar.")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            
            except cv2.error as e:
                print(f"Erro do OpenCV: {e}")
            except Exception as e:
                print(f"Ocorreu um erro inesperado: {e}")
        
        elif escolha == '16':
            rastreamento_objeto_video(VIDEO_LOCAL)

        elif escolha == '17':
            deteccao_com_som(VIDEO_LOCAL, CAMINHO_MUSICA, TEMPLATE_PICA_PAU)
            
        elif escolha == '0':
            print("Saindo...")
            break
        else:
            print("Opcao invalida. Tente novamente.")

# --- Ponto de Entrada do Programa ---
if __name__ == "__main__":
    menu_principal()