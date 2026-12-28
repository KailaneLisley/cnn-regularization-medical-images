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

## Resultados dos experimentos

Foram realizados experimentos comparando uma CNN baseline com quatro técnicas de regularização:

- Data Augmentation;
- Dropout;
- Regularização L2;
- Early Stopping.

Os experimentos foram conduzidos em duas rodadas. Na segunda rodada, foi adotado um procedimento controlado, com sementes fixas e seleção dos melhores pesos com base na perda de validação.

### Comparação na validação — segunda rodada

| Experimento | Acurácia | Precision (Pneumonia) | Recall (Pneumonia) | F1-score (Pneumonia) |
|---|---:|---:|---:|---:|
| Baseline | 96,18% | 97,67% | 97,17% | 97,42% |
| Data Augmentation | **96,37%** | 97,68% | 97,43% | **97,55%** |
| Dropout | 95,61% | 96,68% | 97,43% | 97,06% |
| L2 | 96,18% | 96,95% | **97,94%** | 97,44% |
| Early Stopping | 96,18% | 97,67% | 97,17% | 97,42% |

O Data Augmentation apresentou a maior acurácia e o maior F1-score para Pneumonia. Já a regularização L2 apresentou o maior recall para essa classe.

Nenhuma técnica foi superior em todas as métricas. Os resultados mostram que a avaliação de modelos de classificação deve considerar diferentes indicadores, e não somente a acurácia.

### Avaliação final no conjunto de teste

O modelo Data Augmentation foi selecionado previamente com base nos resultados de validação e avaliado uma única vez no conjunto de teste.

| Métrica | Resultado |
|---|---:|
| Acurácia | 83,81% |
| Precision — Pneumonia | 80,04% |
| Recall — Pneumonia | 98,72% |
| F1-score — Pneumonia | 88,40% |
| Especificidade | 58,97% |

Matriz de confusão:

| Classe real | Previsto Normal | Previsto Pneumonia |
|---|---:|---:|
| Normal | 138 | 96 |
| Pneumonia | 5 | 385 |

O modelo identificou 385 das 390 imagens de Pneumonia, resultando em recall de 98,72%. Entretanto, classificou 96 das 234 imagens Normais como Pneumonia, evidenciando uma dificuldade de reconhecimento dessa classe no conjunto de teste.

A diferença entre os resultados de validação e teste indica que o desempenho observado durante o desenvolvimento não se manteve integralmente na avaliação independente. A distribuição das classes também difere entre os conjuntos, reforçando a importância de analisar as métricas por classe.

### Conclusão

O projeto permitiu implementar uma CNN com PyTorch e investigar, experimentalmente, diferentes técnicas de regularização aplicadas à classificação de imagens médicas.

Os resultados demonstraram que técnicas distintas podem produzir efeitos diferentes sobre precisão, recall, F1-score e especificidade. Também evidenciaram a importância de separar treinamento, validação e teste, preservar os dados de teste durante o desenvolvimento e avaliar o comportamento do modelo em cada classe.

Este projeto possui finalidade exclusivamente educacional. Os resultados não representam validação clínica e o modelo não deve ser utilizado para diagnóstico médico.
