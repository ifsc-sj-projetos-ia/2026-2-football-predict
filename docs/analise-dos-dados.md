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

Foram selecionadas inicialmente as temporadas de 2006 a 2025,
período caracterizado pelo formato de 20 equipes.

Essa escolha permite trabalhar com uma estrutura de campeonato
mais homogênea e simplificar a implementação inicial das
características relacionadas à classificação das equipes.

As temporadas de 2003 a 2005 também estão disponíveis na fonte,
mas possuem quantidades diferentes de equipes e partidas.

Os algoritmos de aprendizado de máquina não exigem que todas
as temporadas possuam a mesma quantidade de partidas.

A inclusão dessas temporadas será avaliada posteriormente,
permitindo investigar o impacto da ampliação do histórico
no desempenho dos modelos.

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

Após o tratamento da duplicata, o dataset processado
possui 7599 partidas únicas.

### Resultado do processamento

| Informação | Quantidade |
| --- | ---: |
| Registros selecionados | 7600 |
| Duplicatas removidas | 1 |
| Partidas únicas | 7599 |
| Equipes distintas | 43 |
| Valores ausentes após a limpeza | 0 |

A quantidade de partidas por temporada é utilizada para
verificar a cobertura e a integridade da base.

Essa informação permanece registrada no relatório de auditoria,
não sendo necessário produzir um gráfico específico para ela.

## 5. Distribuição das classes

### Dataset completo

| Classe | Partidas | Proporção aproximada |
| --- | ---: | ---: |
| Vitória do mandante | 3731 | 49,1% |
| Empate | 2035 | 26,8% |
| Vitória do visitante | 1833 | 24,1% |

Esses valores descrevem a base histórica completa.

### Conjunto de treinamento

| Classe | Partidas | Proporção |
| --- | ---: | ---: |
| Vitória do mandante | 2669 | 50,18% |
| Empate | 1408 | 26,47% |
| Vitória do visitante | 1242 | 23,35% |

A distribuição indica uma maior frequência de vitórias
do mandante.

A avaliação dos modelos não deverá considerar exclusivamente
a acurácia, pois um modelo que sempre prevê a classe mais
frequente pode apresentar uma acurácia aparentemente elevada
sem aprender características relevantes das partidas.

A seleção e o ajuste dos modelos deverão utilizar somente
os conjuntos permitidos em cada etapa.

## 6. Divisão cronológica

| Conjunto | Temporadas | Partidas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Validação | 2020–2022 | 1140 |
| Teste | 2023–2025 | 1140 |

A divisão utiliza temporadas completas.

A ordenação das partidas deve utilizar a data efetiva
de realização, especialmente em situações de adiamento.

A temporada de 2020 terminou em 2021, portanto não é
possível identificar a temporada apenas pelo ano da data.

O conjunto de treinamento será utilizado para o aprendizado
dos modelos.

O conjunto de validação será utilizado para seleção de modelos,
características e ajuste de hiperparâmetros.

O conjunto de teste será reservado para a avaliação final.

## 7. Análise exploratória

Os gráficos exploratórios são produzidos utilizando
exclusivamente o conjunto de treinamento.

### 7.1. Estatísticas gerais

| Indicador | Valor |
| --- | ---: |
| Partidas de treinamento | 5319 |
| Equipes distintas | 40 |
| Total de gols | 13373 |
| Média de gols por partida | 2,5142 |
| Média de gols do mandante | 1,5225 |
| Média de gols do visitante | 0,9917 |

### 7.2. Distribuição das classes

Permite identificar a frequência de cada resultado possível
e compreender o desbalanceamento das classes.

Essa informação será utilizada na definição dos modelos
de referência e das métricas de avaliação.

### 7.3. Evolução dos resultados por temporada

Permite investigar mudanças históricas na frequência de
vitórias do mandante, empates e vitórias do visitante.

Essa análise pode auxiliar na identificação de alterações
no comportamento esportivo ao longo do tempo.

### 7.4. Distribuição de gols

Permite compreender a frequência das diferentes quantidades
de gols registrados nas partidas.

Essa análise fornece informações sobre o comportamento
ofensivo e defensivo geral do campeonato.

### 7.5. Média de gols por temporada

Compara a evolução das médias de gols marcados por mandantes
e visitantes.

A análise auxilia na investigação da vantagem do mando
de campo e de possíveis mudanças históricas na produção
ofensiva das equipes.

### 7.6. Frequência das equipes

Permite identificar clubes com diferentes quantidades
de exemplos históricos no conjunto de treinamento.

Equipes com pouca participação na Série A podem possuir
históricos insuficientes para algumas características
ou modelos.

### 7.7. Auditoria e análise exploratória

A quantidade de partidas por temporada é utilizada como
indicador de qualidade e integridade dos dados.

A análise exploratória prioriza informações relevantes
para compreender o comportamento esportivo e orientar
a construção dos modelos.

Os relatórios são gerados de forma reproduzível pelo módulo
data_exploration.

## 8. Prevenção de vazamento de dados

O placar final é utilizado para definir a variável alvo.

As futuras características deverão considerar exclusivamente
as informações disponíveis antes da partida prevista.

Resultados posteriores, classificações finais do campeonato
e estatísticas da própria partida não poderão ser utilizados
como entrada do modelo.

As transformações que dependem de aprendizado sobre os dados,
como normalização e codificação de categorias, deverão ser
ajustadas somente nos conjuntos permitidos.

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
- Mudanças históricas no futebol podem reduzir a relevância de partidas antigas.

## 10. Expansão futura dos dados

O dataset atual será utilizado como referência inicial
para a implementação e avaliação dos modelos.

Posteriormente, poderão ser incorporadas novas fontes
de informação, incluindo:

- Temporadas anteriores a 2006.
- Estatísticas detalhadas das partidas.
- Resultados de outras competições nacionais e internacionais.
- Informações históricas dos elencos.
- Estatísticas individuais dos jogadores.
- Informações sobre treinadores.

A inclusão de novas fontes dependerá da disponibilidade,
qualidade, cobertura histórica e condições de licenciamento.

Os modelos enriquecidos deverão ser comparados com os
modelos originais utilizando períodos equivalentes.

A ampliação do dataset será considerada vantajosa somente
quando os experimentos demonstrarem benefícios na capacidade
de generalização dos modelos.

## 11. Evidências e referências

### Relatório de auditoria

- [Auditoria dos dados](../reports/data_audit.json)

### Análise exploratória

- [Resumo estatístico](../reports/eda/summary.json)
- [Distribuição das classes](../reports/eda/class_distribution.png)
- [Evolução dos resultados](../reports/eda/result_distribution_by_season.png)
- [Distribuição de gols](../reports/eda/goals_distribution.png)
- [Média de gols por temporada](../reports/eda/mean_goals_by_season.png)
- [Frequência das equipes](../reports/eda/team_frequency.png)

### Fonte original

https://github.com/williamorim/brasileirao

### Confirmação da partida duplicada

https://ge.globo.com/rj/futebol/brasileirao-serie-a/jogo/12-09-2016/fluminense-atletico-mg/

### Confirmação do W.O. duplo de 2016

https://www.uol.com.br/esporte/futebol/campeonatos/brasileiro/serie-a/ultimas-noticias/2016/12/11/chapecoense-x-atletico-mg.amp.htm