# CNNs e técnicas de regularização em imagens médicas

Projeto de estudo prático para compreender, implementar e comparar uma rede neural convolucional (CNN) e quatro técnicas de regularização: Data Augmentation, Dropout, L2 (weight decay) e Early Stopping.

## Objetivo

Construir uma CNN simples para classificação de imagens médicas e observar como estratégias de regularização influenciam o treinamento, o overfitting e a generalização.

## Dataset

A proposta inicial é utilizar o **PneumoniaMNIST**, do projeto [MedMNIST](https://medmnist.com/). São imagens de radiografias de tórax em escala de cinza, redimensionadas para 28 × 28 pixels, em uma tarefa de classificação binária.

> **Aviso:** projeto exclusivamente educacional. Os resultados não são uma ferramenta de diagnóstico nem orientação clínica.

## Ambiente

- Python, PyTorch e Torchvision
- MedMNIST, NumPy, Matplotlib, scikit-learn e Pandas
- Google Colab para executar os notebooks (GPU opcional)
- Git e GitHub para versionamento

O MedMNIST fará o download do conjunto de dados durante a execução. Não envie datasets, checkpoints ou pesos treinados ao GitHub.

## Roteiro de estudo

| Etapa | Notebook | Objetivo |
|---|---|---|
| 1 | `01_exploracao_dados.ipynb` | Explorar imagens, rótulos e divisões do dataset |
| 2 | `02_cnn_baseline.ipynb` | Implementar uma CNN sem regularização adicional |
| 3 | `03_data_augmentation.ipynb` | Aplicar transformações somente aos dados de treino |
| 4 | `04_dropout.ipynb` | Adicionar Dropout e observar seu efeito |
| 5 | `05_l2_regularization.ipynb` | Aplicar L2 por meio de weight decay |
| 6 | `06_early_stopping.ipynb` | Interromper o treinamento com base na validação |
| 7 | `07_comparacao_experimentos.ipynb` | Comparar resultados e registrar conclusões |

## Protocolo experimental

1. Treinar primeiro um modelo baseline.
2. Alterar uma técnica por vez, mantendo o restante tão constante quanto possível.
3. Usar validação para acompanhar o treinamento e escolher configurações.
4. Reservar o conjunto de teste para a avaliação final.
5. Registrar configurações, métricas e observações em `results/experiments.csv`.

Métricas previstas: loss, acurácia, precisão, recall e F1-score. Também serão analisadas curvas de treino/validação e matriz de confusão.

## Estrutura

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_exploracao_dados.ipynb
│   ├── 02_cnn_baseline.ipynb
│   ├── 03_data_augmentation.ipynb
│   ├── 04_dropout.ipynb
│   ├── 05_l2_regularization.ipynb
│   ├── 06_early_stopping.ipynb
│   └── 07_comparacao_experimentos.ipynb
├── docs/
│   └── learning_notes.md
└── results/
    ├── experiments.csv
    └── figures/
```

## Cuidados metodológicos

- Data augmentation será aplicado somente no treino; validação e teste não recebem transformações aleatórias.
- As transformações precisam preservar o significado das imagens médicas.
- O conjunto de teste não será usado para ajustar hiperparâmetros.
- Imagens pequenas e um dataset didático não representam desempenho clínico.

## Status

**Estrutura inicial criada.** As implementações serão desenvolvidas progressivamente durante o estudo.
