# Caderno de aprendizagem

Registre conceitos com suas próprias palavras, dúvidas e conclusões práticas.

## Fundamentos de CNN
- O que é uma imagem para o modelo?
- O que representam canais, altura e largura?
- Para que servem convolução, filtros e mapas de características?
- Qual é o papel de ReLU e pooling?
- Por que usamos camadas totalmente conectadas?

## Treinamento
- O que são época, batch e learning rate?
- O que representam função de perda e otimizador?
- Qual a diferença entre treino, validação e teste?
- Como identificar overfitting nas curvas?

## Técnicas de regularização
### Data Augmentation
- Quais transformações foram usadas e por quê?
- Elas preservam o significado das imagens?

### Dropout
- Em que parte da rede foi inserido?
- Qual probabilidade foi utilizada?
- O que muda entre `train()` e `eval()`?

### L2 / Weight decay
- Qual valor foi testado?
- Como a penalização influencia os pesos?
- Qual otimizador foi utilizado?

### Early Stopping
- Qual métrica de validação foi monitorada?
- Qual foi a paciência (`patience`)?
- Em que época o treinamento foi interrompido?

## Registro por experimento
1. Pergunta investigada.
2. Configuração e hiperparâmetros.
3. O que mudou em relação ao baseline.
4. Comportamento das curvas.
5. Métricas finais.
6. Interpretação e limitações.


# Aprendizados da avaliação final

### 1. Diferença entre validação e teste

A validação foi utilizada para comparar os experimentos e selecionar o modelo final. O conjunto de teste permaneceu reservado até a avaliação final.

O modelo Data Augmentation apresentou 96,37% de acurácia na validação e 83,81% no teste. Essa diferença evidencia que um bom resultado na validação não garante o mesmo desempenho em dados independentes.

### 2. Importância das métricas por classe

A acurácia, isoladamente, não descreve completamente o comportamento de um classificador.

Na avaliação final, o modelo apresentou recall de 98,72% para Pneumonia, mas recall de apenas 58,97% para Normal. Isso significa que conseguiu identificar quase todas as imagens de Pneumonia, mas produziu muitos falsos positivos.

### 3. Matriz de confusão

A matriz de confusão permitiu identificar:
- Verdadeiros negativos: 138;
- Falsos positivos: 96;
- Falsos negativos: 5;
- Verdadeiros positivos: 385.

### 4. Principais aprendizados técnicos

- Implementação de redes convolucionais com PyTorch;
- Preparação de datasets e DataLoaders;
- Construção de ciclos de treinamento e avaliação;
- Aplicação de Data Augmentation, Dropout, L2 e Early Stopping;
- Monitoramento de loss e métricas de classificação;
- Salvamento e carregamento de pesos com `state_dict`;
- Comparação experimental e análise de matrizes de confusão;
- Separação adequada entre treinamento, validação e teste.

### 5. Limitações

Os resultados foram obtidos em um dataset público específico e não devem ser generalizados para outros cenários clínicos. A diferença entre validação e teste também mostra a necessidade de investigações adicionais sobre generalização e reconhecimento da classe Normal.
