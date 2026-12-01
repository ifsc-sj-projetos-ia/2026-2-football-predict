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

O período foi escolhido por utilizar o formato de 20 equipes.

A temporada de 2026 não faz parte desta versão do dataset.

## Estrutura

| Diretório | Finalidade |
| --- | --- |
| `raw/` | Dados originais, sem alterações. |
| `processed/` | Dados limpos e padronizados. |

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
| --- | --- | --- |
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

## Resultado esperado do processamento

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

## Divisão cronológica

| Conjunto | Temporadas |
| --- | --- |
| Treinamento | 2006–2019 |
| Validação | 2020–2022 |
| Teste | 2023–2025 |

Somente informações conhecidas antes de uma partida poderão
ser utilizadas para prever seu resultado.

Os placares da partida atual serão utilizados para construir
a variável alvo, nunca como entrada da própria previsão.

## Licenciamento e atribuição

O repositório de origem apresenta licença MIT.

O mantenedor informa que os dados foram coletados de fontes
como Chance de Gol e Globo Esporte.

Os arquivos CSV não são redistribuídos neste repositório.
O código de coleta permite obter os dados diretamente da fonte.

A licença MIT do FootballPredict AI não se estende automaticamente
aos dados de terceiros ou às suas fontes originais.

## Relatórios

O relatório de auditoria está disponível em:

`reports/data_audit.json`

Os gráficos e estatísticas exploratórias estão disponíveis em:

`reports/eda/`

Consulte também:

[Análise dos dados](../docs/analise-dos-dados.md)