# Engenharia de Características — FootballPredict AI

## 1. Objetivo

Transformar os resultados históricos do Campeonato Brasileiro
Série A em características relevantes para a previsão de
resultados de partidas futuras.

As características serão utilizadas por algoritmos de
Machine Learning tradicional e redes neurais artificiais.

## 2. Dataset de origem

O processamento utiliza o arquivo:

`data/processed/matches_clean.csv`

A base contém 7599 partidas únicas, referentes às temporadas
de 2006 a 2025.

## 3. Prevenção de vazamento temporal

As características de uma partida são calculadas antes
da incorporação de seu resultado ao histórico.

Como o dataset não contém horários das partidas, todas
as partidas de uma mesma data são processadas em conjunto.

Primeiramente são calculadas as características de todas
as partidas daquele dia.

Posteriormente, seus resultados são incorporados ao histórico.

Dessa forma, resultados da própria partida ou de outras
partidas disputadas na mesma data não são utilizados nas
previsões daquele dia.

## 4. Contrato das características

O dataset tabular contém:

- 5 colunas de identificação.
- 95 características numéricas.
- 1 variável alvo.

Total: 101 colunas.

As entradas dos modelos são definidas explicitamente
pela constante FEATURE_COLUMNS.

As colunas de identificação são:

- match_id
- season
- date
- home_team
- away_team

A variável alvo é representada pela coluna target.

Os nomes das equipes são preservados como metadados,
mas não são utilizados diretamente como entradas dos
modelos na primeira versão.

## 5. Indicadores históricos

### 5.1. Desempenho recente

São consideradas as últimas 3, 5 e 10 partidas de cada equipe.

Para cada janela são calculados:

- Quantidade de partidas disponíveis.
- Média de gols marcados.
- Média de gols sofridos.
- Percentual de vitórias.
- Percentual de empates.
- Percentual de derrotas.
- Aproveitamento dos pontos disputados.

Os percentuais são representados em uma escala de 0 a 1.

O aproveitamento é calculado dividindo a quantidade de
pontos conquistados pelo máximo de pontos possíveis.

### 5.2. Mando de campo

São consideradas:

- Últimas cinco partidas do mandante disputadas em casa.
- Últimas cinco partidas do visitante disputadas fora.

São utilizadas as mesmas estatísticas do desempenho recente.

### 5.3. Confrontos diretos

São considerados os últimos cinco confrontos anteriores
entre as duas equipes, independentemente do mando de campo.

As estatísticas são calculadas na perspectiva de cada equipe.

### 5.4. Elo Rating

O Elo Rating representa uma estimativa dinâmica da força
das equipes baseada nos resultados históricos.

| Parâmetro | Valor inicial |
| --- | ---: |
| Rating inicial | 1500 |
| Fator K | 20 |
| Vantagem do mandante | 100 |

O resultado esperado considera a diferença entre os ratings
e a vantagem inicial do mandante.

O resultado observado assume os valores 1 para vitória,
0,5 para empate e 0 para derrota.

O Elo é atualizado somente após a conclusão da partida
e é preservado entre temporadas.

Os parâmetros iniciais poderão ser avaliados em experimentos
posteriores.

### 5.5. Classificação esportiva

São construídos indicadores acumulados na temporada:

- Partidas disputadas.
- Pontos conquistados.
- Pontos por partida.
- Saldo de gols por partida.
- Percentual de vitórias.
- Posição na classificação.
- Posição relativa na classificação.

A posição relativa varia de 0 a 1, sendo 0 a melhor posição.

Os critérios simplificados de classificação são:

1. Pontos.
2. Vitórias.
3. Saldo de gols.
4. Gols marcados.

Equipes empatadas em todos os critérios recebem a mesma posição.

A classificação é reiniciada no início de cada temporada.

Os clubes participantes de uma temporada são tratados como
informação disponível antes do início do campeonato.

A classificação calculada não representa necessariamente
a tabela oficial da CBF, pois não considera punições
administrativas nem todos os critérios de desempate.

### 5.6. Calendário

É calculada a quantidade de dias desde a última partida
registrada na Série A.

Esse indicador não representa necessariamente os dias
efetivos de descanso, pois outras competições ainda
não fazem parte do dataset.

### 5.7. Diferenças entre equipes

São calculadas diferenças entre mandante e visitante:

- Elo Rating.
- Intervalo desde a última partida.
- Pontos por partida na temporada.
- Posição relativa na classificação.
- Aproveitamento nas últimas cinco partidas.

## 6. Ausência de histórico

Uma equipe pode não possuir partidas anteriores suficientes
para completar todas as janelas históricas.

Nesse caso, as estatísticas utilizam somente os registros
efetivamente disponíveis.

Quando não existe histórico, os indicadores são inicializados
com zero e os contadores registram a ausência de partidas.

Equipes sem histórico recebem Elo inicial de 1500.

Não são criados resultados artificiais para preencher
lacunas históricas.

## 7. Dados sequenciais

Os modelos sequenciais recebem duas matrizes por partida:

- Histórico do mandante.
- Histórico do visitante.

Cada matriz possui dimensão 10 x 4.

As quatro características sequenciais são:

| Variável | Descrição |
| --- | --- |
| goals_for | Gols marcados pela equipe. |
| goals_against | Gols sofridos pela equipe. |
| points | Pontos conquistados. |
| is_home | Indicador de mando de campo. |

As partidas são ordenadas da mais antiga para a mais recente
dentro da janela histórica.

As sequências incompletas recebem preenchimento com zeros
à direita.

Máscaras booleanas identificam quais posições representam
partidas reais.

As máscaras deverão ser consideradas durante o treinamento
dos modelos sequenciais.

## 8. Divisão cronológica

| Conjunto | Temporadas | Partidas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Validação | 2020–2022 | 1140 |
| Teste | 2023–2025 | 1140 |

Os períodos são separados por temporadas completas.

A construção do histórico é realizada cronologicamente
sobre toda a base.

Resultados conhecidos de partidas anteriores podem atualizar
os indicadores de partidas posteriores, inclusive durante
a validação e o teste.

Entretanto, os dados de teste não serão utilizados para
ajustar os parâmetros dos classificadores.

Essa metodologia representa previsões realizadas antes
de cada data de partidas.

## 9. Normalização

As características são exportadas sem normalização.

Os modelos que necessitam de normalização deverão ajustar
suas transformações exclusivamente sobre os dados de
treinamento.

A seleção de características e os ajustes de hiperparâmetros
deverão utilizar somente os conjuntos permitidos.

## 10. Arquivos gerados

Os datasets são armazenados em:

`data/processed/features/`

| Arquivo | Finalidade |
| --- | --- |
| train_features.csv | Dados tabulares de treinamento. |
| validation_features.csv | Dados tabulares de validação. |
| test_features.csv | Dados tabulares de teste. |
| train_sequences.npz | Sequências de treinamento. |
| validation_sequences.npz | Sequências de validação. |
| test_sequences.npz | Sequências de teste. |

O relatório de auditoria é armazenado em:

[features_audit.json](../reports/features_audit.json)

O alinhamento entre dados tabulares e sequenciais é
preservado pelo identificador de cada partida.

## 11. Limitações

- O histórico considera somente partidas da Série A.
- Os dias entre partidas não representam necessariamente descanso.
- Equipes promovidas podem possuir históricos desatualizados.
- O Elo pode apresentar limitações após longos períodos de ausência.
- As classificações são aproximações esportivas.
- Horários das partidas não estão disponíveis.
- As características podem apresentar redundância.
- A relevância dos indicadores deverá ser demonstrada experimentalmente.

## 12. Próximas etapas

As características serão utilizadas para implementar
os modelos tradicionais de Machine Learning.

Posteriormente, serão utilizadas as entradas sequenciais
para investigar a aplicação de redes neurais.

A importância das características e o impacto de cada grupo
de indicadores serão avaliados durante os experimentos.