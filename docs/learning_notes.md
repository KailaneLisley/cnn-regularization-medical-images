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
