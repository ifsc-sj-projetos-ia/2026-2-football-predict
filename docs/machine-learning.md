# Machine Learning — FootballPredict AI

## 1. Objetivo

Implementar e comparar modelos tradicionais de Machine Learning
para estimar probabilidades de resultados de partidas do
Campeonato Brasileiro Série A.

O problema é tratado como classificação supervisionada multiclasse.

## 2. Variável alvo

| Identificador | Resultado |
| --- | --- |
| 0 | Vitória do mandante. |
| 1 | Empate. |
| 2 | Vitória do visitante. |

Os classificadores devem produzir probabilidades para as
três classes.

## 3. Dados utilizados

São utilizadas as 95 características numéricas produzidas
na etapa de engenharia de características.

As colunas de identificação são preservadas como metadados
e não são utilizadas como entradas dos classificadores.

| Conjunto | Temporadas | Partidas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Validação | 2020–2022 | 1140 |
| Teste | 2023–2025 | 1140 |

Nesta etapa, somente treinamento e validação são carregados.

O conjunto de teste permanece reservado para a avaliação final.

## 4. Modelos de referência

### 4.1. Dummy most frequent

Prevê sempre a classe mais frequente do treinamento.

É utilizado como referência para verificar se os classificadores
superam uma estratégia simples de classificação.

### 4.2. Dummy prior

Retorna as probabilidades empíricas das classes observadas
no conjunto de treinamento.

É utilizado como principal referência probabilística.

## 5. Modelos tradicionais

### 5.1. Regressão Logística

Classificador probabilístico que utiliza combinações lineares
das características para estimar as probabilidades das classes.

É utilizado um Pipeline contendo StandardScaler e
LogisticRegression.

Configurações experimentadas:

- C igual a 0,1.
- C igual a 1,0.

O limite de iterações é 2000.

### 5.2. Árvore de Decisão

Classificador que constrói regras de decisão a partir
das características fornecidas.

Configurações experimentadas:

- Profundidade máxima igual a 3.
- Profundidade máxima igual a 5.

A quantidade mínima de registros por folha é 20.

### 5.3. Random Forest

Modelo de conjunto que combina múltiplas árvores de decisão.

Configurações experimentadas:

- Profundidade máxima igual a 5.
- Profundidade máxima igual a 10.

Cada configuração utiliza 200 árvores e uma quantidade mínima
de 10 registros por folha.

### 5.4. XGBoost

Modelo de Gradient Boosting que combina árvores de decisão
de maneira sequencial.

Configurações experimentadas:

- Profundidade máxima igual a 2.
- Profundidade máxima igual a 3.

Parâmetros fixos:

| Parâmetro | Valor |
| --- | --- |
| Objetivo | multi:softprob |
| Métrica interna | mlogloss |
| Número de árvores | 200 |
| Taxa de aprendizado | 0,05 |
| Subsample | 0,8 |
| Colsample bytree | 0,8 |
| Método de construção | hist |

## 6. Metodologia de treinamento

Cada configuração candidata é treinada exclusivamente
sobre o conjunto de treinamento.

A configuração com menor Log Loss na validação é selecionada
dentro de cada família de modelos.

São experimentadas dez configurações no total.

Os seis modelos selecionados são armazenados localmente.

Em caso de empate dentro de uma família, é mantida a primeira
configuração experimentada.

O ranking geral utiliza o Log Loss e o identificador
do modelo como critério de desempate.

## 7. Normalização

A Regressão Logística utiliza StandardScaler.

A transformação é ajustada exclusivamente sobre os
dados de treinamento.

Os modelos baseados em árvores não recebem normalização
nesta implementação.

Os pipelines são armazenados integralmente, preservando
as transformações necessárias para futuras previsões.

## 8. Métricas

| Métrica | Interpretação |
| --- | --- |
| Accuracy | Proporção de previsões corretas. |
| Balanced Accuracy | Média do recall das classes presentes. |
| Precision Macro | Média da precisão das três classes. |
| Recall Macro | Média do recall das três classes. |
| F1 Macro | Média do F1-Score das três classes. |
| Log Loss | Erro das probabilidades previstas. |
| Brier Score | Erro quadrático das probabilidades. |
| Matriz de confusão | Distribuição das previsões por classe. |

O Log Loss é utilizado como métrica principal de seleção.

O Brier Score multiclasse considera a média da soma dos
erros quadráticos das probabilidades de cada classe.

Essa convenção possui intervalo entre 0 e 2.

Valores menores de Log Loss e Brier Score representam
melhores resultados probabilísticos.

As probabilidades são organizadas explicitamente na ordem
0, 1 e 2 antes do cálculo das métricas.

A classe prevista corresponde à maior probabilidade.
Em caso de empate, é selecionada a primeira classe
na ordem definida.

## 9. Resultados

Os resultados dos experimentos estão disponíveis em:

[Relatório de validação](../reports/ml/validation_results.json)

O relatório contém:

- Configurações candidatas.
- Configurações selecionadas.
- Métricas de treinamento e validação.
- Métricas individuais por classe.
- Matrizes de confusão.
- Ranking dos modelos.
- Comparação com o Dummy prior.
- Identificação dos datasets e modelos.
- Versões das bibliotecas utilizadas.

O notebook abaixo apresenta tabelas, gráficos e análises:

[Experimentos de Machine Learning](../notebooks/04_machine_learning.ipynb)

Os resultados são preliminares, pois a validação também
é utilizada para selecionar as configurações candidatas.

O desempenho final deverá ser calculado sobre o conjunto
de teste reservado.

## 10. Reprodutibilidade

A semente aleatória utilizada é 42.

Os parâmetros dos modelos e as dependências principais
são documentados.

Os arquivos utilizados são identificados por SHA-256.

A execução utiliza uma thread nos modelos Random Forest
e XGBoost para limitar o paralelismo.

Pequenas diferenças numéricas ou nos arquivos serializados
podem ocorrer entre ambientes e versões de bibliotecas.

Para reproduzir os experimentos, execute:

```bash
python -m football_predict.data_collection
python -m football_predict.data_preprocessing
python -m football_predict.feature_dataset
python -m football_predict.ml_training
```

## 11. Persistência dos modelos

Os modelos selecionados são armazenados em `models/ml/`.

| Arquivo | Modelo |
| --- | --- |
| dummy_most_frequent.joblib | Dummy most frequent. |
| dummy_prior.joblib | Dummy prior. |
| logistic_regression.joblib | Regressão Logística. |
| decision_tree.joblib | Árvore de Decisão. |
| random_forest.joblib | Random Forest. |
| xgboost.joblib | XGBoost. |

Os arquivos de modelos não são versionados no Git.

Eles podem ser reproduzidos executando os scripts
de treinamento.

Arquivos Joblib devem ser carregados somente quando sua
origem for confiável.

A reprodução deve utilizar versões compatíveis das
bibliotecas de treinamento.

## 12. Prevenção de vazamento de dados

As características são construídas cronologicamente
antes da incorporação dos resultados das partidas.

O normalizador é ajustado somente sobre o treinamento.

Os modelos não recebem placares, identificadores ou
resultados da própria partida como entradas.

O conjunto de validação é utilizado para selecionar
hiperparâmetros e modelos.

O conjunto de teste não é carregado nesta etapa.

## 13. Limitações

- A quantidade de configurações experimentadas é limitada.
- As características utilizam somente o histórico da Série A.
- Os dados podem apresentar mudanças de comportamento entre temporadas.
- A classe de empate pode apresentar maior dificuldade de previsão.
- As probabilidades não foram submetidas a uma etapa específica de calibração.
- Os modelos não consideram diretamente lesões, escalações ou outras competições.
- A superioridade dos modelos precisa ser demonstrada experimentalmente.

## 14. Próximas etapas

Implementação de redes neurais MLP e LSTM.

Comparação entre modelos tradicionais e redes neurais.

Avaliação final utilizando o conjunto de teste reservado.

Desenvolvimento de uma interface interativa de previsão.

Investigação de novas fontes de dados e características.