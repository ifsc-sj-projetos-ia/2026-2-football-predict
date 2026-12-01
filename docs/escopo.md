# Escopo do Projeto — FootballPredict AI

## 1. Contextualização

O futebol é um esporte caracterizado pela presença de diversos
fatores que influenciam os resultados das partidas, como o
desempenho recente das equipes, mando de campo, poder ofensivo
e capacidade defensiva.

O FootballPredict AI propõe a utilização de técnicas de Machine
Learning e Deep Learning para identificar padrões em dados
históricos e estimar probabilidades de resultados futuros.

## 2. Objetivo geral

Desenvolver um sistema de Inteligência Artificial capaz de
estimar as probabilidades de vitória do mandante, empate
e vitória do visitante em partidas de futebol.

## 3. Objetivos específicos

- Coletar e analisar dados históricos de partidas.
- Realizar a limpeza e preparação dos dados.
- Construir características relacionadas ao desempenho das equipes.
- Implementar modelos tradicionais de Machine Learning.
- Investigar a aplicação de redes neurais artificiais.
- Comparar o desempenho dos modelos implementados.
- Desenvolver uma interface interativa para demonstração.
- Documentar os experimentos de maneira reproduzível.

## 4. Pergunta de pesquisa

Modelos de Deep Learning que consideram informações históricas
e sequenciais conseguem prever resultados de partidas de futebol
com melhor desempenho que modelos tradicionais de Machine Learning?

## 5. Requisitos funcionais

| ID | Requisito | Prioridade |
| --- | --- | --- |
| RF01 | Coletar dados históricos de futebol. | Obrigatória |
| RF02 | Limpar e preparar os dados. | Obrigatória |
| RF03 | Construir estatísticas históricas das equipes. | Obrigatória |
| RF04 | Treinar modelos de Machine Learning. | Obrigatória |
| RF05 | Avaliar e comparar os classificadores. | Obrigatória |
| RF06 | Permitir a seleção das equipes para previsão. | Obrigatória |
| RF07 | Exibir probabilidades dos três resultados. | Obrigatória |
| RF08 | Exibir métricas dos modelos. | Obrigatória |
| RF09 | Implementar e avaliar uma rede neural MLP. | Alta |
| RF10 | Implementar e avaliar uma rede neural LSTM. | Alta |
| RF11 | Apresentar estatísticas históricas das equipes. | Alta |
| RF12 | Simular resultados de campeonatos. | Opcional |

## 6. Requisitos não funcionais

| ID | Requisito |
| --- | --- |
| RNF01 | Utilizar Python como linguagem principal. |
| RNF02 | Manter o código organizado e documentado. |
| RNF03 | Permitir a reprodução dos experimentos. |
| RNF04 | Utilizar controle de versão com Git. |
| RNF05 | Disponibilizar o código sob licença MIT. |
| RNF06 | Utilizar testes automatizados. |
| RNF07 | Evitar vazamento de dados durante o treinamento. |
| RNF08 | Documentar as fontes e limitações dos dados. |

## 7. Modelos planejados

### Machine Learning

- Dummy Classifier.
- Regressão Logística.
- Árvore de Decisão.
- Random Forest.
- XGBoost.

### Deep Learning

- Multilayer Perceptron (MLP).
- Long Short-Term Memory (LSTM).
- CNN unidimensional (opcional).

## 8. Características planejadas

As características serão definidas conforme a disponibilidade
dos dados selecionados.

Inicialmente, pretende-se utilizar:

- Desempenho nas últimas partidas.
- Média de gols marcados.
- Média de gols sofridos.
- Aproveitamento recente.
- Desempenho como mandante e visitante.
- Histórico de confrontos diretos.
- Posição na classificação antes da partida.
- Elo Rating.
- Dias de descanso.

## 9. Metodologia de avaliação

Os modelos serão avaliados utilizando uma divisão cronológica
dos dados entre treinamento, validação e teste.

As métricas consideradas serão:

- Acurácia.
- Precision.
- Recall.
- F1-Score Macro.
- Log Loss.
- Brier Score multiclasse.
- Matriz de confusão.

Os modelos neurais também serão avaliados por meio das curvas
de treinamento e validação.

O conjunto de teste será reservado para a avaliação final.

A preparação dos dados, a seleção de características e os
ajustes de hiperparâmetros deverão utilizar apenas as
informações permitidas em cada etapa do treinamento.

## 10. Análise ética e limitações

Os resultados de partidas de futebol são influenciados por
fatores que podem não estar representados nos datasets, como
lesões, escalações, decisões de arbitragem e eventos inesperados.

Os dados históricos também podem apresentar vieses relacionados
a campeonatos, equipes, períodos e disponibilidade de informações.

As previsões produzidas pelo sistema são estimativas
probabilísticas e não representam garantias de resultados.

O FootballPredict AI possui finalidade acadêmica e experimental,
não sendo destinado à recomendação de apostas esportivas.

Os datasets utilizados deverão respeitar suas respectivas
condições de licenciamento e utilização.

## 11. Fora do escopo obrigatório

- Previsão de placares exatos.
- Recomendações de apostas esportivas.
- Integração com casas de apostas.
- Análise de partidas em tempo real.
- Detecção de jogadores e bola por visão computacional.
- Identificação automática de escalações.
- Aplicativos móveis.

Essas funcionalidades poderão ser estudadas futuramente,
desde que sejam compatíveis com os objetivos acadêmicos.