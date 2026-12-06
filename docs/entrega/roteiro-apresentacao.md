# Roteiro de apresentação — FootballPredict AI

## Informações

- Instituição: IFSC — Campus São José.
- Curso: Análise e Desenvolvimento de Sistemas.
- Disciplina: Introdução à Ciência de Dados e Aprendizado de Máquina.
- Professor: Ramon Mayor Martins.
- Semestre: 2026.2.
- Duração prevista: 13 minutos.
- Apresentação individual.

---

## Slide 1 — Introdução

Tempo: 30 segundos.

### Palavras-chave

- FootballPredict AI.
- Inteligência Artificial.
- Campeonato Brasileiro.
- Previsões probabilísticas.

### Roteiro

O FootballPredict AI é um projeto de Inteligência Artificial
voltado à previsão de resultados de partidas do Campeonato
Brasileiro Série A.

O objetivo é utilizar dados históricos para estimar as
probabilidades de vitória do mandante, empate e vitória
do visitante, comparando diferentes técnicas de Machine
Learning e Deep Learning.

---

## Slide 2 — Problema e motivação

Tempo: 1 minuto e 30 segundos.

### Palavras-chave

- Imprevisibilidade.
- Dados históricos.
- Desempenho das equipes.
- Classificação multiclasse.
- Pergunta de pesquisa.

### Roteiro

O futebol apresenta um elevado grau de imprevisibilidade,
pois diversos fatores podem influenciar o resultado
de uma partida.

Apesar disso, informações como desempenho recente,
força histórica das equipes e mando de campo podem
contribuir para identificar padrões.

O problema foi estruturado como uma classificação
multiclasse, na qual o modelo estima probabilidades
para três possíveis resultados.

A principal pergunta de pesquisa foi investigar se
modelos de Deep Learning que utilizam informações
históricas e sequenciais conseguem superar os modelos
tradicionais de Machine Learning.

---

## Slide 3 — Dataset e preparação

Tempo: 1 minuto.

### Palavras-chave

- 7599 partidas.
- 43 equipes.
- 20 temporadas.
- Limpeza.
- Divisão cronológica.

### Roteiro

O dataset utilizado contém partidas do Campeonato
Brasileiro Série A, disponibilizadas pelo repositório
brasileirao, de William Nilson de Amorim.

Foram selecionadas as temporadas de 2006 a 2025,
período em que a competição possui 20 equipes.

Após o tratamento de uma duplicata, obtivemos
7599 partidas de 43 equipes diferentes.

Os dados foram divididos cronologicamente.

As temporadas de 2006 a 2019 foram utilizadas
para treinamento, 2020 a 2022 para validação
e 2023 a 2025 para teste final.

Essa divisão evita que informações futuras sejam
utilizadas para orientar o treinamento.

---

## Slide 4 — Engenharia de características

Tempo: 1 minuto.

### Palavras-chave

- 95 características.
- Elo Rating.
- Desempenho recente.
- Classificação.
- Sequências históricas.
- Vazamento de dados.

### Roteiro

Os placares históricos foram transformados em
95 características numéricas.

Entre elas estão o Elo Rating, desempenho recente,
médias de gols, classificação acumulada, mando
de campo e confrontos diretos.

Também foram construídas sequências das últimas
dez partidas de cada equipe, utilizadas pelas
redes neurais recorrentes.

Todas as características são calculadas utilizando
somente resultados anteriores à data da partida.

Isso é fundamental para evitar que o modelo tenha
acesso a informações que não estariam disponíveis
no momento de uma previsão real.

---

## Slide 5 — Modelos e metodologia

Tempo: 1 minuto.

### Palavras-chave

- Scikit-learn.
- XGBoost.
- TensorFlow.
- MLP.
- LSTM.
- Baselines.
- Log Loss.

### Roteiro

Foram implementados classificadores tradicionais,
como Regressão Logística, Árvore de Decisão,
Random Forest e XGBoost.

Também foram desenvolvidas três arquiteturas
de redes neurais: MLP, LSTM e LSTM híbrida.

Além disso, foram realizados experimentos com
balanceamento de classes, calibração, ensemble
e redução de características.

Ao todo, foram avaliados 22 candidatos derivados
de 14 modelos físicos.

A principal métrica de seleção foi o Log Loss,
pois o objetivo do sistema é produzir probabilidades,
e não somente classificar os resultados.

O XGBoost foi selecionado antes do acesso ao
conjunto de teste final.

A temporada de 2022 já integrava a validação dos
modelos originais, portanto somente o teste final
representa a avaliação independente da seleção.

---

## Slide 6 — Demonstração da aplicação

Tempo: 5 minutos.

### Etapa 1 — Página inicial

Tempo: 30 segundos.

Apresentar:

- Quantidade de partidas.
- Características.
- Modelos avaliados.
- Métricas do modelo principal.

Explicar que o dashboard utiliza os modelos
congelados durante a avaliação final.

Nenhum treinamento é realizado durante uma previsão.

### Etapa 2 — Previsão de partida

Tempo: 1 minuto.

Selecionar:

- Temporada.
- Data.
- Partida histórica.
- XGBoost.
- Baseline Elo.
- LSTM híbrida.

Executar a previsão.

Explicar que o sistema reconstrói as características
esportivas anteriores à partida.

### Etapa 3 — Comparação dos modelos

Tempo: 1 minuto.

Apresentar as probabilidades produzidas pelos
diferentes classificadores.

Explicar que os modelos podem apresentar
estimativas diferentes para o mesmo confronto.

Destacar que as três probabilidades de cada
modelo somam aproximadamente 100%.

### Etapa 4 — Política alternativa de decisão

Tempo: 30 segundos.

Alternar entre:

- Maior probabilidade.
- Política alternativa.

Mostrar que as probabilidades permanecem inalteradas.

Explicar que a política alternativa favorece a
identificação dos empates na decisão de classe.

### Etapa 5 — Análise das equipes

Tempo: 1 minuto.

Apresentar:

- Elo Rating.
- Classificação.
- Aproveitamento.
- Histórico recente.
- Confrontos diretos.

Explicar que essas informações representam a
situação esportiva anterior à data selecionada.

### Etapa 6 — Desempenho da IA

Tempo: 1 minuto.

Apresentar:

- Comparação dos modelos.
- Log Loss.
- Matriz de confusão.
- Métricas por temporada.
- Confiabilidade das probabilidades.

Explicar que os resultados foram obtidos no
conjunto de teste reservado.

Retornar para a apresentação.

---

## Slide 7 — Machine Learning e Deep Learning

Tempo: 45 segundos.

### Palavras-chave

- Validação.
- Random Forest.
- XGBoost.
- LSTM híbrida.
- Complexidade.

### Roteiro

Na validação original, o Random Forest apresentou
o menor Log Loss.

A LSTM híbrida foi a melhor arquitetura neural
pelo mesmo critério.

Entretanto, as diferenças entre os melhores
classificadores foram pequenas.

As redes neurais experimentadas não demonstraram
superioridade sobre os melhores modelos tradicionais.

Esse resultado mostra que aumentar a complexidade
do modelo não garante melhores previsões.

---

## Slide 8 — Avaliação final

Tempo: 45 segundos.

### Palavras-chave

- 1140 partidas.
- Teste reservado.
- XGBoost.
- Baseline Elo.
- Generalização.

### Roteiro

Após os experimentos adicionais, o XGBoost foi
selecionado pelo menor Log Loss na temporada de 2022.

No teste final, apresentou aproximadamente 49,65%
de acurácia e Log Loss de 1,0246.

Isso representa uma redução de aproximadamente
2,73% no Log Loss em relação ao Dummy prior.

Porém, o baseline baseado exclusivamente no Elo
apresentou um Log Loss ligeiramente inferior.

Mantivemos o XGBoost como modelo principal porque
sua seleção ocorreu antes do acesso ao teste.

Trocar o modelo com base nos resultados do teste
comprometeria a metodologia experimental.

---

## Slide 9 — Classificação dos empates

Tempo: 1 minuto.

### Palavras-chave

- Recall.
- F1 Macro.
- Política de decisão.
- Multiplicador.
- Trade-off.

### Roteiro

Uma das principais dificuldades identificadas
foi a classificação das partidas empatadas.

Para investigar esse problema, foi desenvolvida
uma política alternativa de decisão.

Essa política utiliza um multiplicador de 1,5
na pontuação de decisão da classe de empate.

No conjunto de teste, o recall dessa classe
aumentou de 2,01% para 27,52%.

A quantidade de empates acertados aumentou
de seis para 82.

O F1 Macro também apresentou melhora.

Por outro lado, a acurácia geral caiu de 49,65%
para 48,16%.

As probabilidades não foram modificadas, e o
Log Loss permaneceu inalterado.

Isso demonstra que diferentes políticas podem
favorecer diferentes objetivos de classificação.

---

## Slide 10 — Conclusões

Tempo: 30 segundos.

### Palavras-chave

- Resultados científicos.
- Limitações.
- Ética.
- Reprodutibilidade.
- Trabalhos futuros.

### Roteiro

O projeto permitiu comparar diferentes técnicas
de Inteligência Artificial e identificar suas
limitações na previsão de resultados esportivos.

O Elo apresentou desempenho competitivo e as
redes neurais não garantiram resultados superiores.

Como trabalhos futuros, podem ser incorporadas
novas fontes de dados e estatísticas esportivas.

As previsões possuem finalidade acadêmica e
experimental, não representam garantias de
resultados nem recomendações de apostas.

Obrigado.

---

# Preparação para a demonstração

Antes da apresentação:

- Confirmar que o ambiente virtual está funcionando.
- Confirmar a disponibilidade do dataset processado.
- Confirmar a instalação dos modelos congelados.
- Executar o Streamlit antecipadamente.
- Definir a partida utilizada na demonstração.
- Testar os modelos selecionados.
- Testar a alternância das políticas de decisão.
- Abrir a apresentação e o dashboard.
- Manter o PDF e as capturas de tela disponíveis.
- Evitar realizar novos treinamentos.
- Ensaiar a apresentação completa.

## Plano de contingência

Caso a aplicação apresente algum problema,
utilizar as capturas armazenadas em:

docs/entrega/imagens/

Caso o PowerPoint não abra corretamente,
utilizar a versão PDF da apresentação.

Os relatórios e gráficos do repositório também
podem ser utilizados para demonstrar os resultados.

---

# Possíveis perguntas do professor

## Por que utilizar Log Loss como métrica principal?

Porque o sistema produz probabilidades para três
resultados possíveis.

O Log Loss avalia a qualidade dessas estimativas
e penaliza previsões incorretas excessivamente
confiantes.

## Por que manter o XGBoost se o Elo apresentou melhor resultado?

Porque o XGBoost foi selecionado antes do acesso
ao conjunto de teste.

Trocar o modelo após consultar o teste invalidaria
a independência da seleção.

## Por que o Deep Learning não apresentou melhores resultados?

A quantidade limitada de exemplos e as informações
disponíveis podem restringir a capacidade de
generalização das redes neurais.

Também foram experimentadas somente algumas
arquiteturas e configurações.

Não é possível concluir que Deep Learning seja
sempre inferior para esse problema.

## Como foi evitado o vazamento de dados?

A divisão dos conjuntos respeita a ordem cronológica.

As características de cada partida utilizam
somente resultados anteriores à sua data.

Os normalizadores foram ajustados exclusivamente
sobre o conjunto de treinamento.

O teste final foi preservado durante a seleção.

## Por que os modelos possuem dificuldade em prever empates?

Os empates representam uma classe difícil de
distinguir utilizando as características atuais.

Além disso, a classe de vitória do mandante
é historicamente mais frequente.

A política alternativa investiga esse problema,
mas apresenta um custo em acurácia e precisão.

## Qual é a diferença entre MLP e LSTM?

A MLP recebe características tabulares.

A LSTM recebe sequências históricas e utiliza
uma arquitetura recorrente para representar
as informações temporais.

A LSTM híbrida combina essas duas representações.

## O sistema consegue prever partidas atuais?

A versão apresentada utiliza dados até dezembro
de 2025.

Portanto, realiza previsões retrospectivas e
simulações dentro do período histórico disponível.

Previsões atualizadas exigiriam a atualização
dos dados esportivos.

## Como os experimentos podem ser reproduzidos?

O repositório disponibiliza o código-fonte,
dependências, notebooks, relatórios e instruções.

Os modelos congelados podem ser instalados
por meio do pacote disponibilizado na Release.

O projeto também utiliza testes automatizados
e integração contínua.

## Por que utilizar apenas um dataset?

Uma fonte inicial permite estabelecer uma
referência experimental consistente.

A incorporação de outras fontes exige verificar
qualidade, compatibilidade, disponibilidade
histórica e condições de utilização.

Isso permanece como trabalho futuro.

## Qual é a principal conclusão do projeto?

A utilização de modelos mais complexos não
garante melhores resultados.

Indicadores esportivos simples, como o Elo,
podem apresentar desempenho competitivo.

A qualidade das informações e a metodologia
de avaliação são tão importantes quanto
a escolha do algoritmo.