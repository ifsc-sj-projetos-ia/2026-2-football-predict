# ⚽ FootballPredict AI

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow-orange)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-green)
![CI](https://github.com/ifsc-sj-projetos-ia/2026-2-football-predict/actions/workflows/ci.yml/badge.svg)

Projeto acadêmico desenvolvido na disciplina de Introdução à
Ciência de Dados e Aprendizado de Máquina (ICD), do curso de
Análise e Desenvolvimento de Sistemas do IFSC - Campus São José.

## 📌 Sobre o projeto

O FootballPredict AI é um sistema de Inteligência Artificial
voltado à previsão de resultados de partidas de futebol,
utilizando dados históricos e estatísticas das equipes.

O projeto compara algoritmos tradicionais de Machine Learning
com modelos de Deep Learning, investigando quais abordagens
apresentam melhor capacidade de generalização.

As previsões são apresentadas na forma de probabilidades
para três resultados possíveis:

- Vitória do mandante.
- Empate.
- Vitória do visitante.

## 🎯 Objetivos

- Analisar dados históricos de futebol.
- Desenvolver características relacionadas ao desempenho das equipes.
- Implementar algoritmos de classificação.
- Comparar modelos tradicionais e redes neurais.
- Avaliar a qualidade das previsões probabilísticas.
- Disponibilizar uma interface interativa.
- Garantir a reprodutibilidade dos experimentos.
- Investigar o impacto da inclusão de novas fontes de informação.

## 📊 Dataset

O projeto utiliza dados históricos do Campeonato Brasileiro Série A,
disponibilizados no repositório brasileirao, mantido por William
Nilson de Amorim.

Fonte:

https://github.com/williamorim/brasileirao

### Informações do dataset

| Característica | Informação |
| --- | --- |
| Campeonato | Campeonato Brasileiro Série A |
| Temporadas | 2006–2025 |
| Quantidade de temporadas | 20 |
| Registros selecionados | 7600 |
| Partidas após a remoção da duplicata | 7599 |
| Equipes distintas | 43 |
| Formato original | CSV |

### Versão da fonte

`95e92fe36aa9cef4e89c2a0b1bf5a6f2cadb3e51`

A versão foi fixada para garantir a reprodutibilidade
dos experimentos.

### Seleção do período histórico

Foram selecionadas inicialmente as temporadas de 2006 a 2025,
período em que o Campeonato Brasileiro Série A utiliza
o formato de 20 equipes.

Essa decisão simplifica a construção inicial de características
relacionadas à classificação e ao desempenho das equipes.

As temporadas anteriores a 2006 poderão ser incorporadas
em experimentos futuros.

### Coleta e preparação

A coleta, a limpeza e a geração de relatórios são executadas
automaticamente por módulos Python.

Os dados originais são preservados e armazenados localmente.

O processamento inclui:

- Seleção do período histórico.
- Padronização das variáveis.
- Conversão dos tipos de dados.
- Tratamento de duplicatas.
- Separação dos placares.
- Criação da variável alvo.
- Ordenação cronológica.
- Validação das temporadas.

### Variável alvo

| Classe | Identificador |
| --- | ---: |
| Vitória do mandante | 0 |
| Empate | 1 |
| Vitória do visitante | 2 |

### Divisão cronológica

| Conjunto | Temporadas | Partidas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Validação | 2020–2022 | 1140 |
| Teste | 2023–2025 | 1140 |

Mais informações:

- [Dados do projeto](data/README.md)
- [Análise dos dados](docs/analise-dos-dados.md)

## 📉 Análise exploratória

Os relatórios de qualidade e os gráficos de análise
exploratória estão disponíveis no diretório reports.

A análise exploratória utilizada para orientar a modelagem
considera somente os dados destinados ao treinamento.

### Estatísticas do conjunto de treinamento

| Indicador | Valor |
| --- | ---: |
| Partidas | 5319 |
| Equipes distintas | 40 |
| Total de gols | 13373 |
| Média de gols por partida | 2,5142 |
| Média de gols do mandante | 1,5225 |
| Média de gols do visitante | 0,9917 |

### Distribuição das classes

| Resultado | Quantidade | Proporção |
| --- | ---: | ---: |
| Vitória do mandante | 2669 | 50,18% |
| Empate | 1408 | 26,47% |
| Vitória do visitante | 1242 | 23,35% |

### Relatórios e gráficos

- [Auditoria dos dados](reports/data_audit.json)
- [Resumo estatístico](reports/eda/summary.json)
- [Distribuição das classes](reports/eda/class_distribution.png)
- [Evolução dos resultados](reports/eda/result_distribution_by_season.png)
- [Distribuição dos gols](reports/eda/goals_distribution.png)
- [Média de gols por temporada](reports/eda/mean_goals_by_season.png)
- [Frequência das equipes](reports/eda/team_frequency.png)

A quantidade de partidas por temporada é utilizada
na auditoria para verificar a integridade dos dados.

## ⚙️ Engenharia de características

Os dados históricos são transformados em indicadores
esportivos calculados antes de cada partida.

| Grupo | Características |
| --- | --- |
| Elo Rating | Força histórica das equipes. |
| Desempenho recente | Últimas 3, 5 e 10 partidas. |
| Poder ofensivo | Média de gols marcados. |
| Poder defensivo | Média de gols sofridos. |
| Mando de campo | Desempenho recente em casa e fora. |
| Confrontos diretos | Últimos cinco confrontos anteriores. |
| Classificação | Pontuação e posição esportiva acumulada. |
| Calendário | Dias desde a última partida registrada. |
| Comparação | Diferenças de desempenho entre as equipes. |

### Dataset tabular

| Informação | Quantidade |
| --- | ---: |
| Características numéricas | 95 |
| Colunas de identificação | 5 |
| Variável alvo | 1 |
| Total de colunas | 101 |

Os nomes das equipes são preservados como metadados.

Somente as características definidas em FEATURE_COLUMNS
são utilizadas como entradas tabulares.

### Dados sequenciais

Para cada partida são produzidas duas sequências históricas:

- Histórico do mandante.
- Histórico do visitante.

Cada sequência possui até 10 partidas anteriores e quatro
características por partida:

- Gols marcados.
- Gols sofridos.
- Pontos conquistados.
- Indicador de mando de campo.

Máscaras booleanas identificam as posições que representam
partidas reais, distinguindo-as do preenchimento artificial.

Mais informações:

- [Engenharia de características](docs/engenharia-de-caracteristicas.md)
- [Auditoria das características](reports/features_audit.json)

## 🧠 Modelos

### Machine Learning

| Modelo | Finalidade |
| --- | --- |
| Dummy most frequent | Referência da classe majoritária. |
| Dummy prior | Referência probabilística. |
| Regressão Logística | Classificação probabilística. |
| Árvore de Decisão | Classificação interpretável. |
| Random Forest | Ensemble de árvores. |
| XGBoost | Gradient Boosting. |

São experimentadas dez configurações de modelos.

A melhor configuração de cada família é selecionada
utilizando o menor Log Loss no conjunto de validação.

Os seis classificadores selecionados são armazenados
localmente no formato Joblib.

A Regressão Logística utiliza StandardScaler dentro de
um Pipeline.

### Deep Learning

| Modelo | Entradas |
| --- | --- |
| MLP | Características tabulares. |
| LSTM | Sequências históricas das equipes. |
| LSTM híbrida | Características tabulares e sequenciais. |

As redes utilizam TensorFlow e Keras.

O treinamento utiliza:

- Otimizador Adam.
- Sparse Categorical Crossentropy.
- Dropout.
- Regularização L2.
- Early Stopping.
- TensorBoard.

Os modelos são armazenados localmente no formato Keras.

## 📈 Avaliação dos modelos

Os modelos são comparados utilizando:

- Acurácia.
- Balanced Accuracy.
- Precision Macro.
- Recall Macro.
- F1-Score Macro.
- Log Loss.
- Brier Score multiclasse.
- Matriz de confusão.
- Métricas individuais por classe.

O Log Loss é utilizado como principal métrica de seleção.

As redes neurais também são avaliadas utilizando curvas
de treinamento e validação.

### Resultados preliminares de Machine Learning

| Modelo | Accuracy | F1 Macro | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0,4640 | 0,2767 | 1,0355 | 0,6236 |
| XGBoost | 0,4798 | 0,3425 | 1,0367 | 0,6252 |
| Árvore de Decisão | 0,4684 | 0,3211 | 1,0446 | 0,6301 |
| Regressão Logística | 0,4719 | 0,3378 | 1,0477 | 0,6333 |
| Dummy prior | 0,4500 | 0,2069 | 1,0741 | 0,6499 |
| Dummy most frequent | 0,4500 | 0,2069 | 19,8240 | 1,1000 |

O Random Forest apresentou o menor Log Loss.

O XGBoost apresentou a maior acurácia e o maior F1 Macro.

A redução do Log Loss do Random Forest em relação ao
Dummy prior foi de aproximadamente 3,59%.

Os resultados também demonstraram dificuldades na
classificação de partidas empatadas.

[Relatório de Machine Learning](reports/ml/validation_results.json)

### Resultados preliminares de Deep Learning

Os resultados das redes neurais, suas curvas de aprendizado,
melhores épocas e métricas estão disponíveis em:

[Relatório de Deep Learning](reports/dl/validation_results.json)

A comparação entre as abordagens utiliza os mesmos conjuntos
de treinamento e validação.

Os resultados podem ser reproduzidos pelos notebooks:

- [Machine Learning](notebooks/04_machine_learning.ipynb)
- [Deep Learning](notebooks/05_deep_learning.ipynb)

Os resultados são preliminares, pois o conjunto de validação
é utilizado na seleção das configurações e melhores épocas.

O conjunto de teste permanece reservado para a avaliação final.

## 🔒 Prevenção de vazamento de dados

Somente informações disponíveis antes da partida podem
ser utilizadas para prever seu resultado.

Todas as partidas de uma mesma data recebem suas
características antes da incorporação dos resultados
daquele dia ao histórico.

A divisão dos dados respeita a ordem cronológica.

Os normalizadores são ajustados exclusivamente sobre
o conjunto de treinamento.

O conjunto de validação é utilizado para seleção de modelos
e ajuste de hiperparâmetros.

O conjunto de teste não é carregado pelos módulos
de treinamento de Machine Learning e Deep Learning.

## 🛠 Tecnologias

| Tecnologia | Finalidade |
| --- | --- |
| Python | Linguagem principal. |
| Pandas | Manipulação de dados. |
| NumPy | Operações numéricas e dados sequenciais. |
| Scikit-learn | Machine Learning. |
| XGBoost | Gradient Boosting. |
| TensorFlow/Keras | Deep Learning. |
| TensorBoard | Monitoramento de treinamentos. |
| Matplotlib | Visualização de dados. |
| Seaborn | Gráficos estatísticos. |
| Plotly | Gráficos interativos. |
| Streamlit | Interface web. |
| Joblib | Persistência de classificadores. |
| Pytest | Testes automatizados. |
| Ruff | Qualidade e formatação de código. |
| GitHub Actions | Integração contínua. |

## 📂 Estrutura do projeto

```text
2026-2-football-predict/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── features/
│   └── README.md
├── docs/
│   ├── escopo.md
│   ├── analise-dos-dados.md
│   ├── engenharia-de-caracteristicas.md
│   ├── machine-learning.md
│   └── deep-learning.md
├── logs/
│   └── tensorboard/
├── models/
│   ├── ml/
│   └── dl/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_machine_learning.ipynb
│   ├── 05_deep_learning.ipynb
│   └── README.md
├── reports/
│   ├── data_audit.json
│   ├── features_audit.json
│   ├── eda/
│   ├── ml/
│   │   └── validation_results.json
│   └── dl/
│       └── validation_results.json
├── src/
│   └── football_predict/
│       ├── __init__.py
│       ├── config.py
│       ├── data_collection.py
│       ├── data_preprocessing.py
│       ├── data_exploration.py
│       ├── feature_engineering.py
│       ├── feature_dataset.py
│       ├── model_data.py
│       ├── model_metrics.py
│       ├── ml_training.py
│       ├── dl_data.py
│       └── dl_training.py
├── tests/
├── .editorconfig
├── .gitignore
├── .python-version
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-deep-learning.txt
├── README.md
└── LICENSE
```

Os datasets, modelos treinados e logs são gerados localmente
e não são versionados no Git.

Os relatórios de resultados são versionados.

## 🚀 Como executar

### Pré-requisitos

- Python 3.12.
- Git.
- pip.

### 1. Clonar o repositório

```bash
git clone https://github.com/ifsc-sj-projetos-ia/2026-2-football-predict.git

cd 2026-2-football-predict
```

### 2. Criar um ambiente virtual

Linux ou macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-deep-learning.txt
python -m pip check
```

As dependências de Deep Learning são necessárias para
treinar as redes neurais e executar a suíte completa de testes.

### 4. Coletar os dados

```bash
python -m football_predict.data_collection
```

Arquivo gerado:

`data/raw/matches.csv`

### 5. Preparar os dados

```bash
python -m football_predict.data_preprocessing
```

Arquivos gerados:

- `data/processed/matches_clean.csv`
- `reports/data_audit.json`

### 6. Gerar a análise exploratória

```bash
python -m football_predict.data_exploration
```

Os gráficos e relatórios serão armazenados em `reports/eda/`.

### 7. Construir as características

```bash
python -m football_predict.feature_dataset
```

Os datasets serão armazenados em `data/processed/features/`.

O relatório será armazenado em `reports/features_audit.json`.

### 8. Treinar os modelos de Machine Learning

```bash
python -m football_predict.ml_training
```

Modelos:

`models/ml/`

Relatório:

`reports/ml/validation_results.json`

### 9. Treinar as redes neurais

```bash
python -m football_predict.dl_training
```

Modelos:

`models/dl/`

Relatório:

`reports/dl/validation_results.json`

### 10. Executar o TensorBoard

```bash
python -m tensorboard.main --logdir logs/tensorboard
```

A interface estará disponível, por padrão, em:

http://localhost:6006

### 11. Executar a aplicação

```bash
python -m streamlit run app/streamlit_app.py
```

A aplicação estará disponível, por padrão, em:

http://localhost:8501

Atualmente, a aplicação apresenta informações gerais sobre
o projeto, os dados e os modelos implementados.

A interface interativa de previsão será implementada
nas próximas etapas.

## 🧪 Testes

Executar os testes:

```bash
python -m pytest -v
```

Verificar a cobertura de instruções:

```bash
python -m pytest --cov=football_predict --cov-report=term-missing
```

Verificar a cobertura de instruções e decisões:

```bash
python -m pytest --cov=football_predict --cov-branch --cov-report=term-missing
```

Gerar relatório HTML:

```bash
python -m pytest --cov=football_predict --cov-branch --cov-report=html
```

Os testes automatizados utilizam dados artificiais.

As validações incluem:

- Integridade e consistência dos dados.
- Prevenção de vazamento temporal.
- Alinhamento dos datasets.
- Consistência das métricas.
- Treinamento e persistência dos modelos.
- Ordenação das probabilidades.
- Validação das sequências e máscaras.
- Normalização das características.
- Treinamento e carregamento das redes neurais.

## ✅ Qualidade de código

```bash
python -m ruff check .
python -m ruff format --check .
```

Para corrigir e formatar:

```bash
python -m ruff check . --fix
python -m ruff format .
```

## 📓 Notebooks

Executar:

```bash
jupyter lab
```

Ordem de execução:

1. 01_data_exploration.ipynb
2. 02_data_preprocessing.ipynb
3. 03_feature_engineering.ipynb
4. 04_machine_learning.ipynb
5. 05_deep_learning.ipynb

Os notebooks documentam os experimentos e reutilizam as
funcionalidades implementadas no pacote principal.

## 🗓 Cronograma

| Semana | Atividades |
| --- | --- |
| 1 | Estruturação, coleta e exploração dos dados. |
| 2 | Engenharia de características e Machine Learning. |
| 3 | Deep Learning, experimentos e avaliação. |
| 4 | Interface, testes, documentação e apresentação. |

## 📋 Status do projeto

- [x] Estrutura inicial do projeto.
- [x] Coleta dos dados.
- [x] Análise exploratória.
- [x] Preparação dos dados.
- [x] Engenharia de características.
- [x] Implementação dos modelos de Machine Learning.
- [x] Implementação dos modelos de Deep Learning.
- [ ] Avaliação e comparação final dos modelos.
- [ ] Interface de previsão.
- [ ] Documentação final.

## 🔮 Expansões futuras

| Expansão | Objetivo |
| --- | --- |
| Histórico ampliado | Incluir temporadas de 2003 a 2005. |
| Estatísticas avançadas | Incorporar finalizações, posse de bola e outros indicadores. |
| Outras competições | Considerar o histórico das equipes em outros campeonatos. |
| Dados dos elencos | Adicionar informações históricas dos jogadores e treinadores. |
| Avaliação enriquecida | Comparar modelos utilizando diferentes conjuntos de informações. |
| Simulação de campeonatos | Estimar possíveis classificações e resultados futuros. |
| CNN 1D | Investigar outra arquitetura para os dados sequenciais. |
| Visão computacional | Investigar a extração de informações de imagens e vídeos. |

A integração de novas fontes dependerá da qualidade,
disponibilidade histórica e condições de licenciamento
dos dados.

O dataset inicial será utilizado como referência para
comparar o impacto das novas informações.

As expansões não fazem parte dos requisitos obrigatórios
da primeira versão do projeto.

## ⚠️ Limitações e ética

O futebol possui um elevado grau de imprevisibilidade.

As previsões dependem da qualidade, representatividade
e disponibilidade dos dados utilizados.

O dataset não contém todas as informações que podem
influenciar o resultado de uma partida, como lesões,
escalações e acontecimentos inesperados.

O histórico considera somente partidas da Série A.

Os indicadores de classificação são aproximações esportivas
e não contemplam punições administrativas.

A quantidade de exemplos pode limitar a capacidade de
generalização das redes neurais.

As probabilidades ainda não passaram por uma etapa
específica de calibração.

A inclusão de novos dados, características ou modelos
não garante automaticamente uma melhoria nas previsões.

Os resultados da validação não representam uma estimativa
independente do desempenho final dos modelos.

O projeto possui finalidade acadêmica e experimental e não
deve ser utilizado como garantia de resultados ou recomendação
de apostas esportivas.

## 📚 Documentação

- [Escopo do projeto](docs/escopo.md)
- [Análise dos dados](docs/analise-dos-dados.md)
- [Engenharia de características](docs/engenharia-de-caracteristicas.md)
- [Machine Learning](docs/machine-learning.md)
- [Deep Learning](docs/deep-learning.md)
- [Documentação dos dados](data/README.md)
- [Documentação dos notebooks](notebooks/README.md)

## 🎓 Instituição

Instituto Federal de Santa Catarina (IFSC)

Campus São José

Curso: Análise e Desenvolvimento de Sistemas (ADS)

Disciplina: Introdução à Ciência de Dados e Aprendizado de Máquina (ICD)

Professor: Ramon Mayor Martins

Semestre: 2026.2

## 📄 Licença

Este projeto é disponibilizado sob a licença MIT.

Consulte o arquivo [LICENSE](LICENSE) para mais informações.

Os dados de terceiros permanecem sujeitos às suas respectivas
condições de licenciamento e utilização.