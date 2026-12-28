# CNNs e técnicas de regularização em imagens médicas

Projeto prático de aprendizagem em **Deep Learning com PyTorch**: implementação de uma rede neural convolucional (CNN) e investigação de quatro técnicas de regularização aplicadas à classificação de imagens de radiografias de tórax.

**Técnicas estudadas:** Data Augmentation, Dropout, L2 (weight decay) e Early Stopping.

> **Aviso:** projeto exclusivamente educacional. O modelo não foi desenvolvido nem validado para diagnóstico ou uso clínico.

## Objetivos

- Explorar e preparar um conjunto de imagens médicas.
- Implementar uma CNN baseline com PyTorch.
- Aplicar e comparar quatro técnicas de regularização.
- Avaliar o comportamento do modelo com métricas por classe e matrizes de confusão.
- Separar treinamento, validação e teste para evitar usar o teste durante a seleção do modelo.

## Dataset

Foi utilizado o **PneumoniaMNIST**, do projeto [MedMNIST](https://medmnist.com/). O dataset contém imagens em escala de cinza de 28 × 28 pixels, divididas em duas classes:

- `0 — Normal`
- `1 — Pneumonia`

| Partição | Quantidade | Finalidade |
|---|---:|---|
| Treinamento | 4.708 | Ajuste dos pesos |
| Validação | 524 | Acompanhamento e seleção |
| Teste | 624 | Avaliação final independente |

As imagens são convertidas em tensores com `transforms.ToTensor()`. O dataset é baixado durante a execução dos notebooks; os arquivos de dados não são armazenados no repositório.

## Arquitetura da CNN

A rede possui duas camadas convolucionais, ReLU, MaxPooling, uma camada totalmente conectada intermediária e uma camada de saída com dois logits:

1. Conv2d: 1 → 16 canais, kernel 3 × 3, padding 1.
2. ReLU e MaxPooling 2 × 2.
3. Conv2d: 16 → 32 canais, kernel 3 × 3, padding 1.
4. ReLU e MaxPooling 2 × 2.
5. Flatten: 32 × 7 × 7 = 1.568 características.
6. Linear: 1.568 → 64, seguida de ReLU.
7. Dropout opcional (p = 0,5).
8. Linear: 64 → 2 logits.

O treinamento utiliza `CrossEntropyLoss` e Adam, com taxa de aprendizado de 0,001.

## Técnicas de regularização

| Técnica | Implementação |
|---|---|
| Data Augmentation | Rotação aleatória de até 10° e espelhamento horizontal (p = 0,5), somente no treino |
| Dropout | Probabilidade de 0,5 na camada totalmente conectada |
| L2 | `weight_decay = 0.0001` no Adam |
| Early Stopping | Monitoramento da perda de validação; paciência 3 e `min_delta = 0.001` na segunda rodada |

## Resultados

Foram realizadas duas rodadas. Os valores da primeira rodada correspondem à avaliação dos pesos finais; na segunda rodada controlada, foi selecionado o melhor checkpoint de cada modelo pela perda de validação. Por isso, as rodadas devem ser analisadas separadamente.

### Primeira rodada

| Experimento | Épocas | Loss treino | Loss validação | Acurácia validação |
|---|---:|---:|---:|---:|
| Baseline | 10 | 0,0912 | 0,1157 | 95,80% |
| Data Augmentation | 10 | 0,1199 | 0,1226 | 96,18% |
| Dropout | 10 | 0,1105 | 0,1041 | 96,76% |
| L2 | 10 | 0,0835 | 0,0906 | 96,76% |
| Early Stopping | 14 | 0,0846 | 0,0881 | 96,95% |

### Segunda rodada controlada — validação

| Experimento | Acurácia | Precision — Pneumonia | Recall — Pneumonia | F1-score — Pneumonia |
|---|---:|---:|---:|---:|
| Baseline | 96,18% | 97,67% | 97,17% | 97,42% |
| Data Augmentation | **96,37%** | **97,68%** | 97,43% | **97,55%** |
| Dropout | 95,61% | 96,68% | 97,43% | 97,06% |
| L2 | 96,18% | 96,95% | **97,94%** | 97,44% |
| Early Stopping | 96,18% | 97,67% | 97,17% | 97,42% |

Data Augmentation obteve a maior acurácia e o maior F1-score para Pneumonia. L2 apresentou o maior recall para Pneumonia. Nenhuma técnica foi superior em todas as métricas.

### Avaliação final — conjunto de teste

O modelo Data Augmentation foi escolhido previamente com base nos resultados de validação e avaliado uma única vez no conjunto de teste.

| Métrica | Resultado |
|---|---:|
| Acurácia | 83,81% |
| Precision — Pneumonia | 80,04% |
| Recall — Pneumonia | 98,72% |
| F1-score — Pneumonia | 88,40% |
| Especificidade para Pneumonia | 58,97% |
| Recall — Normal | 58,97% |
| F1-score — Normal | 73,21% |

**Matriz de confusão — teste**

| Classe real | Previsto Normal | Previsto Pneumonia |
|---|---:|---:|
| Normal | 138 | 96 |
| Pneumonia | 5 | 385 |

![Matriz de confusão do modelo Data Augmentation no conjunto de teste](results/figures/confusion_matrix_test_data_augmentation.png)

O modelo identificou 385 das 390 imagens com Pneumonia, mas classificou 96 das 234 imagens Normais como Pneumonia. Portanto, o recall elevado para Pneumonia veio acompanhado de especificidade de 58,97%. A acurácia caiu de 96,37% na validação para 83,81% no teste, evidenciando que o desempenho observado durante a seleção não se manteve integralmente na avaliação independente.

A proporção de imagens Normais também foi diferente entre as partições: 25,76% na validação e 37,50% no teste. Essa diferença deve ser considerada na interpretação, mas não explica necessariamente, sozinha, a queda observada.

## Conclusões e limitações

O projeto demonstrou, na prática, como implementar uma CNN, aplicar técnicas de regularização e analisar diferentes métricas de classificação. Os resultados reforçam que acurácia isolada não é suficiente e que o conjunto de teste deve permanecer separado durante a escolha do modelo.

A comparação controlada foi realizada com uma semente fixa e sem múltiplas repetições ou intervalos de confiança. O dataset possui imagens pequenas e resultados específicos dessa base; portanto, não é possível generalizar o desempenho para cenários clínicos. O modelo não deve ser utilizado para diagnóstico.

Para uma análise completa da metodologia, dos resultados das duas rodadas, da matriz de confusão e das limitações, consulte o [relatório final](docs/relatorio_final.md).

## Estrutura do repositório

```text
.
├── README.md
├── .gitignore
├── requirements.txt
├── docs/
│   ├── learning_notes.md
│   └── relatorio_final.md
├── notebooks/
│   ├── 01_exploracao_dados.ipynb
│   ├── 02_cnn_baseline.ipynb
│   ├── 03_data_augmentation.ipynb
│   ├── 04_dropout.ipynb
│   ├── 05_l2_regularization.ipynb
│   ├── 06_early_stopping.ipynb
│   └── 07_comparacao_experimentos.ipynb
└── results/
    ├── experiments.csv
    ├── experiments_rodada2.csv
    ├── classification_reports.csv
    ├── test_evaluation.csv
    ├── test_classification_report.csv
    ├── figures/
    └── models/
```

Os cinco arquivos `.pth` em `results/models/` são os pesos salvos dos modelos da segunda rodada. O dataset não é versionado.

## Como executar

1. Clone o repositório.
2. Instale as dependências com `pip install -r requirements.txt`.
3. Abra os notebooks em ordem no Google Colab ou em um ambiente Jupyter com Python e PyTorch instalados.
4. O MedMNIST fará o download dos dados quando necessário.

## Tecnologias

- Python
- PyTorch e Torchvision
- MedMNIST
- NumPy e Pandas
- Matplotlib e Seaborn
- scikit-learn
- Google Colab, Jupyter, Git e GitHub
