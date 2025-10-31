# Detecção de Regiões com DoG

Script em Python para detecção de regiões (blobs) em imagens locais utilizando **Difference of Gaussians (DoG)** da biblioteca scikit-image.  
Aplica pré-processamento (conversão para tons de cinza, redução de ruído e equalização de contraste), identifica as regiões e exibe o resultado visualmente com métricas básicas no terminal.

### Execução
```bash
pip install scikit-image matplotlib numpy pandas
python dog_detect.py caminho/para/imagem.jpg --threshold 0.05 --max-sigma 40

Parâmetros

--min-sigma e --max-sigma: controlam o tamanho mínimo e máximo das regiões detectadas

--sigma-ratio: define o fator de variação entre escalas

--threshold: ajusta a sensibilidade (menor = mais regiões)

--overlap: define a sobreposição máxima entre blobs

--pixel-size-mm: converte métricas para milímetros se informado

O programa mostra no terminal a quantidade de regiões detectadas, a porcentagem de cobertura e uma visualização gráfica com as detecções sobre a imagem.
