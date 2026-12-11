# 📦 Classificação de Materiais de Embalagens com CNN e Data Augmentation

> Projeto acadêmico do IFSP · Python · TensorFlow/Keras · Pillow

Este projeto utiliza Visão Computacional e Redes Neurais Convolucionais (CNNs) com TensorFlow/Keras para classificar imagens de embalagens e recipientes em **6 categorias de materiais**: `brown-glass`, `cardboard`, `green-glass`, `metal`, `plastic` e `white-glass`.

O estudo compara o desempenho de uma CNN treinada sem alterações nas imagens contra a mesma arquitetura treinada com **Data Augmentation**, analisando o comportamento em validação estatística e em um conjunto de teste real capturado em ambiente doméstico.

---

## 📊 Base de Dados e Pré-processamento

- **Dataset Público:** [Garbage Classification (12 classes) - Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification). Foram extraídas as **6 classes** relacionadas a embalagens (entre 607 e 891 imagens por classe).
- **Conjunto de Teste Real (`dataset/minhas_fotos/`):** 12 imagens próprias capturadas sob iluminação variada, contendo reflexos metálicos/vítreos e rótulos coloridos.

**Etapas de Pré-processamento:**

1. **Padronização RGB (`src/fix_images.py`):** Conversão via `Pillow` de imagens com canal Alpha (`RGBA`) ou escala de cinza para 3 canais (`RGB`).
2. **Redimensionamento:** Padronização de todas as imagens para **`150x150` pixels**.
3. **Particionamento:** Divisão de 80% para treino e 20% para validação (`seed=123`).
4. **Normalização:** Camada `layers.Rescaling(1./255)` para escalar os pixels para `[0, 1]`.
5. **Data Augmentation (Experimento 2):** Aplicação dinâmica de `RandomRotation(0.2)`, `RandomContrast(0.2)` e `RandomBrightness(0.2)` durante o treinamento.

---

## 📈 Métricas e Resultados

Os gráficos completos de curvas de aprendizado (`curvas_*.png`), matrizes de confusão (`matriz_*.png`) e métricas detalhadas (`metricas_relatorio.txt` com _Precision_, _Recall_ e _F1-Score_) estão disponíveis na pasta `results/`.

| Experimento                 | Acurácia (Validação Dataset)  | Acurácia (12 Fotos Reais) | Macro F1 (Fotos Reais) | Comportamento Observado                                                                                                                            |
| :-------------------------- | :---------------------------: | :-----------------------: | :--------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Modelo sem Augmentation** | ~72% (época 15) / 87% (split) |     **50,0%** (6/12)      |        **0.41**        | Forte _overfitting_ (treino chegou a ~97% enquanto _val_loss_ subiu acima de 1.75). Falhou totalmente em `cardboard` e `green-glass`.              |
| **Modelo com Augmentation** | ~76% (época 15) / 80% (split) |     **66,7%** (8/12)      |        **0.56**        | Curvas de treino e validação convergentes (_val_loss_ caiu até ~0.64). Elevou o F1 de `plastic` de 0.44 para **0.75** e `cardboard` para **0.50**. |

### Curvas de aprendizado

| Sem augmentation | Com augmentation |
|:---:|:---:|
| ![Curvas sem augmentation](results/curvas_modelo_sem_aug.png) | ![Curvas com augmentation](results/curvas_modelo_com_aug.png) |

### Matrizes de confusão nas 12 fotos reais

| Sem augmentation | Com augmentation |
|:---:|:---:|
| ![Matriz sem augmentation](results/matriz_fotos_reais_modelo_sem_aug.png) | ![Matriz com augmentation](results/matriz_fotos_reais_modelo_com_aug.png) |

---

## ⚠️ Limitações do Estudo

- **Tamanho do conjunto de teste real:** A avaliação prática conta com 12 imagens próprias, servindo para análise qualitativa de erros (reflexos e rótulos), sem significância estatística isolada.
- **Granularidade das classes:** O dataset classifica por **material e cor do vidro** (`brown-glass`, `white-glass`, `green-glass`), e não pelo formato funcional do recipiente (ex.: garrafa PET vs. pote plástico).
- **Domínio das imagens (_Domain Shift_):** As imagens do Kaggle possuem fundos mais limpos e centralizados do que fotos tiradas em prateleiras e geladeiras.
- **Fundo preto na conversão RGBA → RGB:** Imagens `.png` com transparência tiveram o fundo preenchido com preto (`0, 0, 0`) na conversão para RGB, criando contrastes artificiais nas bordas.
- **Transparência e reflexos:** Vidro transparente (`white-glass`) absorve as cores do ambiente de fundo, mantendo alta taxa de confusão em ambos os modelos.

---

## 🚀 Melhorias Possíveis

- **Transfer Learning:** Utilizar arquiteturas pré-treinadas no ImageNet (como `MobileNetV2` ou `ResNet50`) para extrair bordas e texturas com maior precisão.
- **Regularização e Controle de Treino:** Adicionar camadas de `Dropout` e `EarlyStopping` para interromper o treinamento no ponto ótimo de validação.
- **Expansão do Augmentation e Dataset:** Incluir `RandomFlip` e `RandomZoom` no pipeline, além de ampliar o conjunto de fotos reais balanceadas entre todas as classes.

---

## 🛠️ Como Executar

1. Crie e ative o ambiente virtual: `python -m venv .venv` e `.\.venv\Scripts\Activate.ps1`
2. Instale as dependências: `pip install -r requirements.txt`
3. Baixe o dataset no Kaggle e extraia as 6 pastas para `dataset/treino/`.
4. Execute em sequência:
   ```powershell
   python src/fix_images.py
   python src/train.py
   python src/evaluate.py
   ```
