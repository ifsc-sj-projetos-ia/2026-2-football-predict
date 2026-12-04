# Dashboard — FootballPredict AI

## 1. Objetivo

Disponibilizar uma interface interativa para realizar
previsões de resultados de partidas de futebol,
consultar informações esportivas e analisar o desempenho
dos modelos de Inteligência Artificial.

A aplicação utiliza Streamlit e Plotly.

## 2. Páginas

| Página | Finalidade |
| --- | --- |
| Início | Apresentação do projeto e dos resultados. |
| Previsão de partidas | Estimativa das probabilidades e comparação dos modelos. |
| Análise das equipes | Consulta ao histórico esportivo. |
| Desempenho da IA | Visualização das métricas e dos experimentos. |

## 3. Modalidades de previsão

### 3.1. Partida histórica

Permite selecionar uma partida registrada nas temporadas
de 2023 a 2025.

As características são reconstruídas utilizando somente
os resultados anteriores à data da partida.

O placar verdadeiro é apresentado após a previsão,
exclusivamente para comparação.

Os modelos permanecem congelados, sem novos treinamentos.

### 3.2. Simulação hipotética

Permite escolher mandante, visitante e data de referência
dentro de uma temporada histórica.

As equipes devem pertencer à temporada selecionada.

A simulação representa um confronto individual e não
modifica o histórico esportivo ou a classificação.

## 4. Características

A aplicação reutiliza a implementação de FeatureBuilder.

São produzidas 95 características tabulares e duas
sequências históricas de até 10 partidas.

Os resultados do dia selecionado não são incorporados
ao estado histórico das equipes.

A lista de participantes da temporada é considerada
uma informação conhecida previamente.

As características são compatíveis com os contratos
utilizados durante o treinamento e a avaliação.

## 5. Modelos

O XGBoost é o modelo principal, conforme a decisão
registrada antes da avaliação final.

Também podem ser utilizados os demais candidatos:

- Classificadores tradicionais.
- Redes neurais.
- Baselines.
- Modelos balanceados.
- Modelos calibrados.
- Ensemble.

A aplicação não realiza novos treinamentos.

As dependências dos candidatos são resolvidas
automaticamente.

## 6. Política de decisão

A política padrão escolhe a classe com maior
probabilidade.

A política alternativa utiliza um multiplicador
de empate igual a 1,5, selecionado durante a validação.

Essa política foi avaliada especificamente para o
modelo principal.

As probabilidades originais não são modificadas.

| Indicador no teste | Original | Alternativa |
| --- | ---: | ---: |
| Acurácia | 49,65% | 48,16% |
| F1 Macro | 0,3512 | 0,4086 |
| Recall de empates | 2,01% | 27,52% |

A classificação pela política alternativa não deve
ser confundida com o resultado mais provável.

## 7. Análise das equipes

São apresentados:

- Elo Rating.
- Posição esportiva acumulada.
- Aproveitamento nas últimas partidas.
- Média de gols marcados e sofridos.
- Histórico recente.
- Confrontos diretos.

As informações representam o estado histórico
anterior à data selecionada.

Os indicadores consideram exclusivamente partidas
do Campeonato Brasileiro Série A.

## 8. Desempenho da IA

A aplicação apresenta os resultados versionados
nos relatórios de avaliação.

São exibidos:

- Métricas dos 22 candidatos.
- Comparação com baselines.
- Matrizes de confusão.
- Desempenho por temporada.
- Diagramas de confiabilidade.
- Importância dos grupos de características.
- Comparação das políticas de decisão.

A importância dos grupos foi calculada sobre o
Random Forest na temporada de 2022.

Ela não representa uma explicação individual
das previsões produzidas pelo XGBoost.

## 9. Distribuição dos modelos

Os arquivos Joblib e Keras não são versionados
diretamente no Git.

A distribuição utiliza um pacote contendo os 14
artefatos associados à avaliação final.

O pacote possui o nome:

`footballpredict-models-v1.zip`

Para exportar os modelos originais:

```bash
python -m football_predict.model_bundle \
    export tmp/footballpredict-models-v1.zip
```

Para instalar um pacote obtido de fonte confiável:

```bash
python -m football_predict.model_bundle \
    install tmp/footballpredict-models-v1.zip
```

Os identificadores SHA-256 são verificados antes
da instalação e do carregamento dos modelos.

Arquivos existentes com conteúdo diferente não são
sobrescritos automaticamente.

A verificação de integridade não substitui a
necessidade de confiar na origem dos arquivos
serializados.

## 10. Executar a aplicação

Com o ambiente virtual ativado:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-deep-learning.txt
python -m pip check
```

Preparar os dados:

```bash
python -m football_predict.data_collection
python -m football_predict.data_preprocessing
```

Instalar os modelos congelados, caso ainda não estejam
disponíveis localmente.

Executar:

```bash
python -m streamlit run app/streamlit_app.py
```

Endereço padrão:

http://localhost:8501

Não é necessário treinar novamente os modelos ou
executar a avaliação final para utilizar o dashboard.

## 11. Limitações

- O histórico esportivo termina em dezembro de 2025.
- Não são disponibilizadas previsões atualizadas de 2026.
- A aplicação não considera lesões, escalações ou outras competições.
- As simulações hipotéticas não atualizam o histórico.
- A política alternativa pode reduzir a acurácia geral.
- As probabilidades são estimativas experimentais.
- O baseline Elo apresentou menor Log Loss que o XGBoost
  no conjunto de teste.
- Não foi demonstrada superioridade estatística entre os modelos.

## 12. Ética

O FootballPredict AI possui finalidade acadêmica
e experimental.

As previsões não representam garantias de resultados
nem recomendações de apostas esportivas.

A aplicação apresenta probabilidades e limitações,
evitando tratar as estimativas como certezas.