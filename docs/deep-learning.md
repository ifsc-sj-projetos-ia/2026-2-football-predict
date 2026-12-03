# Deep Learning — FootballPredict AI

## 1. Objetivo

Investigar a utilização de redes neurais artificiais para
prever resultados de partidas do Campeonato Brasileiro Série A.

Os experimentos comparam modelos que utilizam características
tabulares, sequências históricas e a combinação dessas informações.

## 2. Dados utilizados

| Conjunto | Temporadas | Partidas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Validação | 2020–2022 | 1140 |
| Teste | 2023–2025 | 1140 |

Somente treinamento e validação são utilizados nesta etapa.

Cada partida possui 95 características tabulares e duas
sequências históricas de até 10 partidas por equipe.

Cada registro sequencial contém:

- Gols marcados.
- Gols sofridos.
- Pontos conquistados.
- Indicador de mando de campo.

Máscaras booleanas identificam as partidas reais.

Os arquivos tabulares e sequenciais são relacionados pelo
identificador das partidas.

## 3. Arquiteturas

### 3.1. MLP

A Multilayer Perceptron recebe as 95 características tabulares.

A arquitetura possui:

- Normalização das entradas.
- Camada densa com 64 neurônios.
- Dropout.
- Camada densa com 32 neurônios.
- Dropout.
- Camada de saída Softmax com três neurônios.

### 3.2. LSTM

A Long Short-Term Memory recebe separadamente as sequências
históricas do mandante e do visitante.

A arquitetura utiliza uma camada LSTM compartilhada
com 32 unidades.

Os vetores produzidos são concatenados e encaminhados
para uma camada densa com 32 neurônios, seguida por Dropout
e uma camada Softmax de saída.

As máscaras são fornecidas explicitamente à camada LSTM.

A implementação otimizada por cuDNN é desabilitada para
permitir o processamento de sequências inteiramente mascaradas.

### 3.3. LSTM híbrida

A arquitetura híbrida combina características tabulares
e sequências históricas.

O ramo tabular utiliza normalização e uma camada densa
com 32 neurônios.

Os ramos sequenciais utilizam a camada LSTM compartilhada.

Os vetores resultantes são concatenados e encaminhados
para uma camada densa e uma camada de saída Softmax.

## 4. Configurações de treinamento

| Parâmetro | Valor |
| --- | --- |
| Épocas máximas | 60 |
| Batch size | 64 |
| Otimizador | Adam |
| Taxa de aprendizado | 0,001 |
| Dropout | 0,2 |
| Regularização L2 | 0,0001 |
| Paciência do Early Stopping | 8 |
| Semente aleatória | 42 |

A função de perda utilizada é Sparse Categorical Crossentropy.

O Early Stopping monitora a entropia cruzada da validação
sem considerar a penalidade adicional de regularização.

Os pesos correspondentes à melhor época são restaurados.

A normalização utiliza exclusivamente os dados de treinamento.

## 5. Resultados

Os resultados estão disponíveis em:

[Relatório de Deep Learning](../reports/dl/validation_results.json)

O relatório registra:

- Arquiteturas implementadas.
- Quantidade de parâmetros.
- Configurações utilizadas.
- Épocas executadas.
- Melhor época.
- Curvas de treinamento e validação.
- Métricas gerais e individuais por classe.
- Matrizes de confusão.
- Ranking pelo menor Log Loss.
- Versões das bibliotecas.
- Identificadores SHA-256 dos arquivos.

## 6. Comparação com Machine Learning

As referências iniciais obtidas na etapa anterior são:

| Modelo | Accuracy | F1 Macro | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0,4640 | 0,2767 | 1,0355 | 0,6236 |
| XGBoost | 0,4798 | 0,3425 | 1,0367 | 0,6252 |
| Árvore de Decisão | 0,4684 | 0,3211 | 1,0446 | 0,6301 |
| Regressão Logística | 0,4719 | 0,3378 | 1,0477 | 0,6333 |
| Dummy prior | 0,4500 | 0,2069 | 1,0741 | 0,6499 |

Os resultados representam a avaliação preliminar de 2020 a 2022.

O notebook verifica os identificadores dos datasets antes
de comparar os modelos tradicionais e as redes neurais.

O desempenho das redes deve ser interpretado considerando
a quantidade limitada de exemplos de treinamento.

## 7. Previsão de empates

Os modelos tradicionais apresentaram baixo recall de empates.

A avaliação das redes neurais considera especialmente
esse indicador e as matrizes de confusão.

Nesta primeira implementação não são utilizados pesos
diferenciados para as classes.

Estratégias adicionais de classificação e calibração poderão
ser avaliadas durante a próxima etapa.

## 8. Execução

Instalar as dependências:

```bash
python -m pip install -r requirements-deep-learning.txt
```

Gerar os datasets, caso necessário:

```bash
python -m football_predict.data_collection
python -m football_predict.data_preprocessing
python -m football_predict.feature_dataset
```

Treinar as redes:

```bash
python -m football_predict.dl_training
```

Executar o TensorBoard:

```bash
python -m tensorboard.main --logdir logs/tensorboard
```

O TensorBoard permite acompanhar as métricas por época.

## 9. Persistência

Os modelos são armazenados em `models/dl/`.

| Arquivo | Arquitetura |
| --- | --- |
| mlp.keras | MLP |
| lstm.keras | LSTM |
| hybrid_lstm.keras | LSTM híbrida |

As transformações utilizadas na arquitetura são preservadas
junto aos modelos.

Os modelos e logs não são versionados no Git.

O relatório de resultados é versionado para documentar
os experimentos.

## 10. Testes

Os testes utilizam datasets artificiais.

São verificadas as dimensões, máscaras, probabilidades,
normalização, treinamento, persistência e carregamento
das redes neurais.

O teste de integração utiliza duas épocas para reduzir
o consumo de recursos.

O GitHub Actions instala as dependências de Deep Learning
e executa os testes das três arquiteturas.

## 11. Limitações

- O conjunto de treinamento possui somente 5319 partidas.
- O histórico considera exclusivamente partidas da Série A.
- As arquiteturas e hiperparâmetros são propostas iniciais.
- As probabilidades não foram submetidas à calibração.
- Não existe garantia de superioridade das redes neurais.
- Resultados podem variar entre ambientes computacionais.
- O conjunto de validação também é utilizado pelo Early Stopping.

## 12. Próximas etapas

Comparar modelos tradicionais e redes neurais.

Investigar estratégias para melhorar as probabilidades
e o desempenho das classes menos previstas.

Definir os modelos finais antes de utilizar o conjunto
de teste reservado.

## 13. Referências

- https://keras.io/api/layers/recurrent_layers/lstm/
- https://keras.io/api/layers/preprocessing_layers/numerical/normalization/
- https://keras.io/api/callbacks/early_stopping/
- https://www.tensorflow.org/

Notebook:

[Experimentos de Deep Learning](../notebooks/05_deep_learning.ipynb)