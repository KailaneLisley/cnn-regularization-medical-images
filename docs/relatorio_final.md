# Relatório final — CNNs e técnicas de regularização em imagens médicas

## 1. Resumo executivo

Este projeto teve como objetivo desenvolver, em PyTorch, uma rede neural convolucional (CNN) para classificação binária de imagens de radiografias de tórax e investigar o efeito de quatro técnicas de regularização: Data Augmentation, Dropout, regularização L2 (weight decay) e Early Stopping.

Foram conduzidas duas rodadas de experimentos. Na segunda rodada, os treinamentos foram controlados por sementes fixas e os melhores pesos foram selecionados com base na perda de validação. O modelo Data Augmentation foi escolhido antes da avaliação final por apresentar a maior acurácia (96,37%) e o maior F1-score para Pneumonia (97,55%) na validação.

Na avaliação independente, realizada uma única vez no conjunto de teste, o modelo alcançou 83,81% de acurácia e 98,72% de recall para Pneumonia. Entretanto, a especificidade foi de 58,97%, indicando que uma parcela expressiva das imagens Normais foi classificada incorretamente como Pneumonia. Essa diferença entre validação e teste é um dos principais achados do projeto e reforça a importância de analisar métricas por classe e avaliar a generalização.

> **Aviso:** projeto exclusivamente educacional. O modelo não foi desenvolvido nem validado para uso clínico, não deve ser utilizado para diagnóstico e não substitui avaliação profissional.

## 2. Objetivos

### Objetivo geral

Implementar uma CNN simples para classificação de imagens médicas e comparar experimentalmente técnicas de regularização, observando seus efeitos sobre o treinamento e o desempenho de validação.

### Objetivos específicos

- Explorar o conjunto PneumoniaMNIST e compreender seus rótulos e partições.
- Implementar uma CNN baseline em PyTorch.
- Aplicar individualmente Data Augmentation, Dropout, L2 e Early Stopping.
- Padronizar o protocolo de treinamento e comparar métricas.
- Analisar relatórios por classe e matrizes de confusão.
- Selecionar um modelo com base na validação e avaliá-lo no conjunto de teste.
- Documentar resultados, limitações e aprendizados.

## 3. Base de dados

Foi utilizado o **PneumoniaMNIST**, disponibilizado pelo projeto [MedMNIST](https://medmnist.com/). O conjunto contém imagens de radiografias de tórax em escala de cinza, redimensionadas para 28 × 28 pixels, com duas classes:

- **0 — Normal**
- **1 — Pneumonia**

As partições utilizadas foram:

| Partição | Imagens | Uso |
|---|---:|---|
| Treinamento | 4.708 | Ajuste dos pesos |
| Validação | 524 | Acompanhamento e seleção do modelo |
| Teste | 624 | Avaliação final independente |

A distribuição observada nos relatórios foi de 135 imagens Normais e 389 com Pneumonia na validação; no teste, 234 Normais e 390 com Pneumonia. Portanto, a proporção entre as classes não foi idêntica nas duas partições.

As imagens foram convertidas em tensores com `transforms.ToTensor()`, resultando em tensores de formato `[1, 28, 28]` e valores normalizados para o intervalo de 0 a 1. Os lotes foram organizados com tamanho 32. Os rótulos foram ajustados para o formato unidimensional esperado por `CrossEntropyLoss`.

## 4. Arquitetura da CNN

A mesma arquitetura-base foi utilizada nos experimentos, com a possibilidade de ativar Dropout na camada totalmente conectada:

| Etapa | Operação | Saída |
|---|---|---|
| Entrada | Imagem em escala de cinza | 1 × 28 × 28 |
| 1 | Conv2d: 1 → 16, kernel 3 × 3, padding 1 + ReLU | 16 × 28 × 28 |
| 2 | MaxPooling 2 × 2 | 16 × 14 × 14 |
| 3 | Conv2d: 16 → 32, kernel 3 × 3, padding 1 + ReLU | 32 × 14 × 14 |
| 4 | MaxPooling 2 × 2 | 32 × 7 × 7 |
| 5 | Flatten | 1.568 características |
| 6 | Linear: 1.568 → 64 + ReLU | 64 |
| 7 | Dropout opcional (p = 0,5) | 64 |
| Saída | Linear: 64 → 2 | 2 logits |

A função de perda foi `CrossEntropyLoss`, e o otimizador foi Adam com taxa de aprendizado de 0,001. A saída da rede contém logits para as duas classes; a classe prevista é obtida pelo maior logit.

## 5. Técnicas investigadas

### 5.1 Baseline

CNN sem técnica adicional de regularização. Serviu como referência para as comparações.

### 5.2 Data Augmentation

Aplicado exclusivamente às imagens de treinamento, com rotação aleatória de até 10 graus e espelhamento horizontal com probabilidade de 0,5. Validação e teste receberam apenas a transformação básica para tensor.

### 5.3 Dropout

Camada com probabilidade de 0,5 após a primeira camada totalmente conectada e antes da camada de saída. Durante a avaliação, a rede foi colocada em modo `eval()`, desativando o comportamento estocástico do Dropout.

### 5.4 Regularização L2

Implementada por meio de `weight_decay = 0.0001` no otimizador Adam, penalizando pesos elevados durante o treinamento.

### 5.5 Early Stopping

Monitorou a perda de validação para interromper o treinamento quando não havia melhora suficiente. Na segunda rodada, foram utilizados limite máximo de 20 épocas, paciência de 3 épocas e `min_delta = 0.001`.

## 6. Protocolo experimental

Foram realizadas duas rodadas.

### Primeira rodada

Cada experimento foi treinado por 10 épocas, exceto Early Stopping, que tinha limite de 20 épocas e foi interrompido na época 14. As métricas registradas correspondem à avaliação realizada ao final do treinamento daquela rodada.

| Experimento | Épocas executadas | Loss treino | Loss validação | Acurácia validação |
|---|---:|---:|---:|---:|
| Baseline | 10 | 0,0912 | 0,1157 | 95,80% |
| Data Augmentation | 10 | 0,1199 | 0,1226 | 96,18% |
| Dropout | 10 | 0,1105 | 0,1041 | 96,76% |
| L2 | 10 | 0,0835 | 0,0906 | 96,76% |
| Early Stopping | 14 | 0,0846 | 0,0881 | 96,95% |

### Segunda rodada controlada

A segunda rodada foi executada para permitir uma comparação padronizada e preservar os pesos dos modelos. Foram utilizadas semente 42, lote de 32 imagens, Adam com taxa de aprendizado 0,001 e seleção do melhor checkpoint pela perda de validação para todos os modelos.

Os modelos sem Early Stopping foram treinados por 10 épocas. O Early Stopping teve limite de 20 épocas, paciência 3 e `min_delta = 0.001`. Os pesos de cada modelo foram salvos em `results/models/`.

**Importante:** os valores da primeira e da segunda rodada não devem ser misturados como se fossem obtidos pelo mesmo critério. Na primeira rodada, a avaliação foi feita com os pesos finais do treinamento; na segunda, foram selecionados os melhores pesos conforme a perda de validação.

## 7. Resultados da segunda rodada — validação

| Experimento | Acurácia | Precision — Pneumonia | Recall — Pneumonia | F1-score — Pneumonia |
|---|---:|---:|---:|---:|
| Baseline | 96,18% | 97,67% | 97,17% | 97,42% |
| Data Augmentation | **96,37%** | **97,68%** | 97,43% | **97,55%** |
| Dropout | 95,61% | 96,68% | 97,43% | 97,06% |
| L2 | 96,18% | 96,95% | **97,94%** | 97,44% |
| Early Stopping | 96,18% | 97,67% | 97,17% | 97,42% |

O Data Augmentation obteve a maior acurácia e o maior F1-score para Pneumonia. A regularização L2 obteve o maior recall para Pneumonia. O Dropout apresentou a menor acurácia entre os modelos avaliados nessa rodada.

Nenhuma técnica foi superior em todas as métricas. O baseline permaneceu competitivo, indicando que a introdução de regularização não garante, por si só, melhoria em todos os indicadores.

### Matrizes de confusão na validação

Considerando Normal como classe 0 e Pneumonia como classe 1:

| Experimento | VN | FP | FN | VP |
|---|---:|---:|---:|---:|
| Baseline | 126 | 9 | 11 | 378 |
| Data Augmentation | 126 | 9 | 10 | 379 |
| Dropout | 122 | 13 | 10 | 379 |
| L2 | 123 | 12 | 8 | 381 |
| Early Stopping | 126 | 9 | 11 | 378 |

Na segunda rodada, Baseline e Early Stopping selecionaram o melhor checkpoint na mesma época (época 9) e apresentaram as mesmas métricas. O Early Stopping interrompeu o treinamento na época 12, mas a seleção do melhor checkpoint permaneceu na época 9. Como a semente e a sequência de treinamento foram controladas, esse resultado é compatível com a configuração utilizada; não significa que Early Stopping seja sempre equivalente ao baseline.

## 8. Seleção do modelo e avaliação no teste

O modelo Data Augmentation foi selecionado **antes** de observar os resultados do teste, com base na maior acurácia e no maior F1-score para Pneumonia na validação. O conjunto de teste foi então utilizado uma única vez para estimar o desempenho final desse modelo.

### Métricas no teste

| Métrica | Resultado |
|---|---:|
| Acurácia | 83,81% |
| Precision — Pneumonia | 80,04% |
| Recall — Pneumonia | 98,72% |
| F1-score — Pneumonia | 88,40% |
| Especificidade para Pneumonia | 58,97% |
| Recall — Normal | 58,97% |
| F1-score — Normal | 73,21% |

### Matriz de confusão no teste

| Classe real | Previsto Normal | Previsto Pneumonia |
|---|---:|---:|
| Normal | 138 | 96 |
| Pneumonia | 5 | 385 |

O modelo identificou 385 das 390 imagens com Pneumonia e deixou de identificar 5. Por outro lado, 96 das 234 imagens Normais foram classificadas como Pneumonia. Assim, o recall elevado para Pneumonia coexistiu com uma especificidade relativamente baixa.

A precisão para Pneumonia de 80,04% também mostra que parte das previsões positivas estava incorreta. A acurácia de 83,81%, isoladamente, não revela essa assimetria entre as classes.

### Diferença entre validação e teste

A acurácia caiu de 96,37% na validação para 83,81% no teste. Além disso, a proporção de imagens Normais foi diferente: 135/524 (25,76%) na validação e 234/624 (37,50%) no teste.

Essa diferença na composição das partições pode influenciar as métricas agregadas, mas não explica necessariamente, por si só, toda a queda de desempenho. Os resultados indicam que o modelo não manteve no teste o desempenho observado na validação, especialmente no reconhecimento da classe Normal. Investigações adicionais seriam necessárias para identificar as causas.

## 9. Discussão

Os experimentos mostram que diferentes técnicas de regularização podem afetar de maneira distinta o comportamento do modelo. Na validação, Data Augmentation favoreceu a acurácia e o F1-score para Pneumonia, enquanto L2 favoreceu o recall dessa classe.

A avaliação final trouxe uma conclusão igualmente importante: a seleção de um modelo por métricas de validação não garante desempenho equivalente em dados de teste. A análise por classe e a matriz de confusão revelaram erros que ficariam menos evidentes se apenas a acurácia fosse reportada.

O resultado deve ser interpretado dentro do escopo do experimento. Não é possível concluir que Data Augmentation seja universalmente a melhor técnica, nem que o modelo seja adequado para uso médico.

## 10. Limitações

- O experimento utiliza um único dataset público, com imagens reduzidas a 28 × 28 pixels.
- A comparação controlada foi realizada com uma semente fixa, sem múltiplas repetições para estimar variabilidade.
- Não foram calculados intervalos de confiança nem conduzidos testes estatísticos entre as técnicas.
- A composição das classes difere entre validação e teste.
- Apenas o modelo selecionado foi avaliado no conjunto de teste; os demais não foram comparados nessa partição.
- As transformações de Data Augmentation foram simples e podem não representar todas as variações relevantes.
- O conjunto e o protocolo são educacionais e não representam validação clínica.

## 11. Possíveis trabalhos futuros

- Repetir os experimentos com diferentes sementes e reportar média e desvio-padrão.
- Investigar a diferença de desempenho entre as partições e a sensibilidade do modelo à classe Normal.
- Avaliar curvas ROC e Precision-Recall, além de métricas por classe.
- Experimentar arquiteturas mais robustas e estratégias de aumento de dados justificadas para o domínio.
- Realizar análise de erros com inspeção qualitativa de exemplos classificados incorretamente.
- Manter um protocolo de avaliação independente e evitar ajustar o modelo com base nos resultados do teste.

## 12. Estrutura do repositório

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

Os arquivos `.pth` versionados em `results/models/` correspondem aos pesos dos cinco modelos da segunda rodada. O dataset não é armazenado no repositório: ele é baixado pelo MedMNIST durante a execução.

## 13. Conclusão final

O projeto cumpriu seu objetivo didático: construir uma CNN em PyTorch, implementar e comparar quatro técnicas de regularização e realizar uma avaliação final separada do processo de seleção.

Mais do que identificar a maior métrica de validação, o trabalho demonstrou a importância de manter um protocolo experimental consistente, registrar os resultados, analisar o desempenho por classe e reconhecer as limitações de generalização. A diferença entre validação e teste não invalida o aprendizado obtido; ela fornece uma evidência concreta de por que a avaliação independente é indispensável em projetos de Machine Learning.
