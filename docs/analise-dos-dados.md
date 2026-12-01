# Análise dos Dados — FootballPredict AI

## 1. Objetivo

Selecionar uma base histórica de partidas de futebol que
permita a construção de modelos de classificação supervisionada.

A base deve permitir estimar probabilidades de vitória do
mandante, empate e vitória do visitante.

## 2. Dataset selecionado

Foi selecionado o dataset brasileirao, disponibilizado por
William Nilson de Amorim.

Fonte:

https://github.com/williamorim/brasileirao

Versão:

95e92fe36aa9cef4e89c2a0b1bf5a6f2cadb3e51

O dataset disponibiliza resultados históricos do Campeonato
Brasileiro Série A em formato CSV.

## 3. Justificativa da escolha

A fonte foi selecionada considerando:

- Disponibilidade pública.
- Facilidade de coleta.
- Quantidade de temporadas.
- Estrutura tabular.
- Presença de variáveis categóricas e temporais.
- Possibilidade de construção de características históricas.
- Possibilidade de fixar uma versão dos dados.

Foram selecionadas as temporadas de 2006 a 2025,
período caracterizado pelo formato de 20 equipes.

## 4. Qualidade dos dados

A inspeção da fonte identificou 7600 registros no
período selecionado.

Foi identificado um registro duplicado referente à partida
entre Fluminense e Atlético MG, disputada em 12/09/2016.

Os registros de identificadores 5606 e 5607 representam
a mesma partida.

O processamento mantém o registro de menor identificador
e remove a duplicata.

O confronto entre Chapecoense e Atlético MG da última rodada
de 2016 não foi disputado.

Não foi criado um resultado artificial para esse confronto.

Após o tratamento da duplicata, são esperadas 7599 partidas
únicas.

## 5. Distribuição das classes

| Classe | Partidas | Proporção aproximada |
| --- | ---: | ---: |
| Vitória do mandante | 3731 | 49,1% |
| Empate | 2035 | 26,8% |
| Vitória do visitante | 1833 | 24,1% |

A distribuição indica uma maior frequência de vitórias
do mandante.

Esses valores descrevem a base histórica completa.
A seleção e o ajuste dos modelos deverão utilizar
somente os conjuntos permitidos em cada etapa.

## 6. Divisão cronológica

| Conjunto | Temporadas | Partidas esperadas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Validação | 2020–2022 | 1140 |
| Teste | 2023–2025 | 1140 |

A divisão utiliza temporadas completas.

A ordenação das partidas deve utilizar a data efetiva
de realização, especialmente em situações de adiamento.

A temporada de 2020 terminou em 2021, portanto não é
possível identificar a temporada apenas pelo ano da data.

## 7. Análise exploratória

Os gráficos exploratórios são produzidos utilizando
o conjunto de treinamento.

- Distribuição dos resultados das partidas.
- Quantidade de partidas por temporada.
- Distribuição de gols.
- Frequência de equipes.
- Estatísticas descritivas.

Os relatórios são gerados de forma reproduzível pelo módulo
data_exploration.

## 8. Prevenção de vazamento de dados

O placar final é utilizado para definir a variável alvo.

As futuras características deverão considerar exclusivamente
as informações disponíveis antes da partida prevista.

Resultados posteriores, classificações finais do campeonato
e estatísticas da própria partida não poderão ser utilizados
como entrada do modelo.

O conjunto de teste será reservado para a avaliação final.

## 9. Limitações

- A fonte não passou por validação formal, conforme o mantenedor.
- O arquivo principal não inclui posse de bola ou finalizações.
- Lesões e escalações não estão disponíveis.
- Alterações históricas nos nomes das equipes podem exigir revisão.
- O histórico considera somente partidas da Série A.
- Dias de descanso representam o intervalo entre partidas registradas.
- Equipes promovidas podem possuir pouco histórico recente na Série A.
- Resultados esportivos apresentam incerteza inerente.
- Partidas decididas administrativamente podem exigir investigação adicional.

## 10. Evidências e referências

Relatório de auditoria:

[Auditoria dos dados](../reports/data_audit.json)

Análise exploratória:

[Resumo estatístico](../reports/eda/summary.json)

[Distribuição das classes](../reports/eda/class_distribution.png)

[Partidas por temporada](../reports/eda/matches_per_season.png)

[Distribuição de gols](../reports/eda/goals_distribution.png)

Fonte original:

https://github.com/williamorim/brasileirao

Confirmação da partida duplicada:

https://ge.globo.com/rj/futebol/brasileirao-serie-a/jogo/12-09-2016/fluminense-atletico-mg/

Confirmação do W.O. duplo de 2016:

https://www.uol.com.br/esporte/futebol/campeonatos/brasileiro/serie-a/ultimas-noticias/2016/12/11/chapecoense-x-atletico-mg.amp.htm 