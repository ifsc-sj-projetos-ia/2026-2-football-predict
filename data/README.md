# Dados do FootballPredict AI

Este diretório é destinado ao armazenamento dos dados utilizados
nos experimentos de Machine Learning e Deep Learning.

## Estrutura

| Diretório | Finalidade |
| --- | --- |
| `raw/` | Dados originais, sem alterações. |
| `processed/` | Dados limpos, transformados e preparados. |

## Fonte dos dados

A fonte definitiva dos dados será selecionada durante a etapa
de coleta e análise exploratória.

Serão priorizados datasets públicos contendo resultados
históricos de partidas de futebol.

## Informações desejadas

- Data da partida.
- Campeonato e temporada.
- Equipe mandante.
- Equipe visitante.
- Gols do mandante.
- Gols do visitante.
- Resultado final.
- Estatísticas complementares, quando disponíveis.

## Processamento

Os dados originais devem ser preservados.

As transformações realizadas deverão ser reproduzíveis por meio
de scripts ou notebooks versionados no repositório.

O processamento deverá considerar:

- Valores ausentes.
- Registros duplicados.
- Inconsistências nos nomes das equipes.
- Padronização dos tipos de dados.
- Ordenação cronológica.
- Engenharia de características.
- Codificação de variáveis categóricas.
- Prevenção de vazamento de dados.

## Divisão dos dados

A divisão entre treinamento, validação e teste deverá respeitar
a ordem cronológica das partidas.

Somente informações disponíveis antes de uma partida poderão
ser utilizadas como entrada para sua previsão.

## Licenciamento

A fonte, a versão e as condições de utilização de cada dataset
deverão ser documentadas antes da sua utilização.

A licença MIT do projeto não se estende automaticamente
aos datasets de terceiros.