# Dados do FootballPredict AI

Este diretório armazena os dados históricos utilizados nos
experimentos de Machine Learning e Deep Learning.

## Fonte dos dados

Dataset: brasileirao

Autor: William Nilson de Amorim

Repositório:

https://github.com/williamorim/brasileirao

Arquivo original:

`data-raw/csv/matches.csv`

Versão utilizada:

`95e92fe36aa9cef4e89c2a0b1bf5a6f2cadb3e51`

A versão da fonte foi fixada para garantir a reprodutibilidade
dos experimentos.

## Período selecionado

Campeonato Brasileiro Série A, temporadas de 2006 a 2025.

O período inicial foi escolhido por utilizar o formato de 20 equipes.

A temporada de 2026 não faz parte desta versão do dataset.

## Estrutura

| Diretório | Finalidade |
| --- | --- |
| `raw/` | Dados originais, sem alterações. |
| `processed/` | Dados limpos e padronizados. |
| `processed/features/` | Dados tabulares e sequenciais para os modelos. |

## Como obter os dados

Com o ambiente virtual ativado, execute:

```bash
python -m football_predict.data_collection
```

Para realizar a limpeza:

```bash
python -m football_predict.data_preprocessing
```

Para gerar os relatórios exploratórios:

```bash
python -m football_predict.data_exploration
```

Para construir os datasets de características:

```bash
python -m football_predict.feature_dataset
```

## Variáveis originais

| Variável | Tipo | Descrição |
| --- | --- | --- |
| id_match | Inteiro | Identificador da partida. |
| season | Inteiro | Temporada do campeonato. |
| date | Temporal | Data da partida. |
| home | Categórico | Equipe mandante. |
| away | Categórico | Equipe visitante. |
| score | Texto | Placar final. |

## Variáveis processadas

| Variável | Tipo | Descrição |
| --- | --- | --- |
| match_id | Inteiro | Identificador da partida. |
| season | Inteiro | Temporada do campeonato. |
| date | Temporal | Data real da partida. |
| home_team | Categórico | Equipe mandante. |
| away_team | Categórico | Equipe visitante. |
| home_goals | Inteiro | Gols do mandante. |
| away_goals | Inteiro | Gols do visitante. |
| result | Categórico | Resultado H, D ou A. |
| target | Inteiro | Classe numérica do resultado. |

## Variável alvo

| Classe | Resultado | Identificador |
| --- | --- | ---: |
| H | Vitória do mandante | 0 |
| D | Empate | 1 |
| A | Vitória do visitante | 2 |

## Tratamento realizado

- Seleção do período histórico.
- Padronização dos nomes das colunas.
- Conversão dos tipos de dados.
- Remoção de espaços desnecessários.
- Separação do placar.
- Remoção de registros duplicados.
- Validação de registros conflitantes.
- Construção da variável alvo.
- Ordenação cronológica.
- Verificação da cobertura das temporadas.

## Resultado do processamento

| Informação | Quantidade |
| --- | ---: |
| Registros selecionados | 7600 |
| Duplicatas removidas | 1 |
| Partidas processadas | 7599 |
| Equipes distintas | 43 |

A temporada de 2016 possui 379 partidas únicas.

O confronto entre Fluminense e Atlético MG de 12/09/2016
aparece duplicado na fonte.

O confronto entre Chapecoense e Atlético MG da última rodada
de 2016 não foi disputado e não recebeu um placar artificial.

## Engenharia de características

Foram construídas características relacionadas a:

- Elo Rating.
- Desempenho recente.
- Gols marcados e sofridos.
- Desempenho em casa e fora.
- Histórico de confrontos diretos.
- Classificação esportiva acumulada.
- Intervalo desde a última partida registrada.
- Diferenças de desempenho entre as equipes.

O contrato tabular possui 95 características numéricas,
5 colunas de identificação e 1 variável alvo.

As entradas sequenciais possuem até 10 partidas anteriores
por equipe, representadas por quatro características.

Máscaras booleanas distinguem partidas reais do preenchimento.

Consulte:

[Engenharia de características](../docs/engenharia-de-caracteristicas.md)

## Divisão cronológica

| Conjunto | Temporadas | Partidas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Validação | 2020–2022 | 1140 |
| Teste | 2023–2025 | 1140 |

## Arquivos de treinamento

Os arquivos são gerados em `processed/features/`.

| Arquivo | Finalidade |
| --- | --- |
| train_features.csv | Características de treinamento. |
| validation_features.csv | Características de validação. |
| test_features.csv | Características de teste. |
| train_sequences.npz | Sequências de treinamento. |
| validation_sequences.npz | Sequências de validação. |
| test_sequences.npz | Sequências de teste. |

Os arquivos NPZ contêm:

- match_ids
- target
- home_sequences
- away_sequences
- home_masks
- away_masks

Os identificadores permitem alinhar as características
tabulares e sequenciais.

## Prevenção de vazamento

Somente informações conhecidas antes de uma partida poderão
ser utilizadas para prever seu resultado.

Os placares da partida atual são utilizados para construir
a variável alvo e atualizar o histórico após a partida.

As características de todas as partidas de uma mesma data
são calculadas antes da incorporação de seus resultados.

A normalização será ajustada posteriormente sobre os
dados de treinamento.

## Licenciamento e atribuição

O repositório de origem apresenta licença MIT.

O mantenedor informa que os dados foram coletados de fontes
como Chance de Gol e Globo Esporte.

Os arquivos CSV e NPZ não são redistribuídos neste repositório.

O código permite obter e gerar os dados de forma reproduzível.

A licença MIT do FootballPredict AI não se estende automaticamente
aos dados de terceiros ou às suas fontes originais.

## Relatórios

- [Auditoria dos dados](../reports/data_audit.json)
- [Resumo exploratório](../reports/eda/summary.json)
- [Auditoria das características](../reports/features_audit.json)

Os gráficos exploratórios estão disponíveis em `reports/eda/`.

Consulte também:

[Análise dos dados](../docs/analise-dos-dados.md)