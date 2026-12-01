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

O projeto busca comparar algoritmos tradicionais de Machine
Learning com modelos de Deep Learning, investigando quais
abordagens apresentam melhor capacidade de generalização.

As previsões serão apresentadas na forma de probabilidades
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
| Formato | CSV |

### Versão da fonte

`95e92fe36aa9cef4e89c2a0b1bf5a6f2cadb3e51`

A versão foi fixada para garantir a reprodutibilidade
dos experimentos.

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

| Conjunto | Temporadas |
| --- | --- |
| Treinamento | 2006–2019 |
| Validação | 2020–2022 |
| Teste | 2023–2025 |

Mais informações:

[Dados do projeto](data/README.md)

[Análise dos dados](docs/analise-dos-dados.md)

## 📉 Análise exploratória

Os relatórios de qualidade e os gráficos de análise
exploratória estão disponíveis no diretório reports.

A análise exploratória utilizada para orientar a modelagem
considera somente os dados destinados ao treinamento.

- [Auditoria dos dados](reports/data_audit.json)
- [Resumo estatístico](reports/eda/summary.json)
- [Distribuição das classes](reports/eda/class_distribution.png)
- [Partidas por temporada](reports/eda/matches_per_season.png)
- [Distribuição dos gols](reports/eda/goals_distribution.png)

## ⚙️ Engenharia de características

As características planejadas incluem:

- Resultados recentes.
- Gols marcados e sofridos.
- Aproveitamento das equipes.
- Mando de campo.
- Histórico de confrontos.
- Elo Rating.
- Posição na classificação.
- Dias desde a última partida registrada na Série A.

A construção dessas características será realizada
nas próximas etapas do projeto.

Somente informações disponíveis antes do início da partida
poderão ser utilizadas para prever seu resultado.

## 🧠 Modelos planejados

### Machine Learning

| Modelo | Finalidade |
| --- | --- |
| Dummy Classifier | Baseline estatístico. |
| Regressão Logística | Classificação probabilística. |
| Árvore de Decisão | Classificação interpretável. |
| Random Forest | Ensemble de árvores de decisão. |
| XGBoost | Gradient Boosting. |

### Deep Learning

| Modelo | Finalidade |
| --- | --- |
| MLP | Rede neural para dados tabulares. |
| LSTM | Análise sequencial do desempenho das equipes. |
| CNN 1D | Análise convolucional de sequências, opcional. |

## 📈 Avaliação dos modelos

Os modelos serão comparados utilizando:

- Acurácia.
- Precision.
- Recall.
- F1-Score Macro.
- Log Loss.
- Brier Score multiclasse.
- Matriz de confusão.

As redes neurais também serão avaliadas utilizando curvas
de treinamento e validação.

A divisão dos dados respeitará a ordem cronológica das partidas,
evitando o uso de informações futuras durante as previsões.

### Resultados

Os resultados dos modelos ainda não estão disponíveis.

As métricas serão adicionadas após a realização dos
experimentos de treinamento e avaliação.

## 🛠 Tecnologias

| Tecnologia | Finalidade |
| --- | --- |
| Python | Linguagem principal. |
| Pandas | Manipulação de dados. |
| NumPy | Operações numéricas. |
| Scikit-learn | Machine Learning. |
| XGBoost | Gradient Boosting. |
| TensorFlow/Keras | Deep Learning. |
| TensorBoard | Monitoramento de treinamentos. |
| Matplotlib | Visualização de dados. |
| Seaborn | Gráficos estatísticos. |
| Plotly | Gráficos interativos. |
| Streamlit | Interface web. |
| Joblib | Persistência de modelos. |
| Pytest | Testes automatizados. |
| Ruff | Qualidade e formatação de código. |
| GitHub Actions | Integração contínua. |

## 📂 Estrutura do projeto

```text
2026-2-football-predict/
├── .github/
├── app/
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── docs/
│   ├── escopo.md
│   └── analise-dos-dados.md
├── models/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── README.md
├── reports/
│   ├── data_audit.json
│   └── eda/
├── src/
│   └── football_predict/
│       ├── __init__.py
│       ├── config.py
│       ├── data_collection.py
│       ├── data_preprocessing.py
│       └── data_exploration.py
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
python -m pip check
```

### 4. Instalar dependências de Deep Learning (opcional)

```bash
python -m pip install -r requirements-deep-learning.txt
```

### 5. Coletar os dados

```bash
python -m football_predict.data_collection
```

O arquivo original será armazenado em:

`data/raw/matches.csv`

### 6. Preparar os dados

```bash
python -m football_predict.data_preprocessing
```

O dataset processado será armazenado em:

`data/processed/matches_clean.csv`

O relatório de auditoria será armazenado em:

`reports/data_audit.json`

### 7. Gerar a análise exploratória

```bash
python -m football_predict.data_exploration
```

Os gráficos e relatórios serão armazenados em:

`reports/eda/`

### 8. Executar a aplicação

```bash
python -m streamlit run app/streamlit_app.py
```

A aplicação estará disponível, por padrão, no endereço:

http://localhost:8501

Atualmente, a aplicação apresenta as informações gerais do
projeto e do dataset selecionado.

## 🧪 Testes

Executar os testes:

```bash
python -m pytest
```

Executar os testes detalhadamente:

```bash
python -m pytest -v
```

Verificar a cobertura do pacote principal:

```bash
python -m pytest --cov=football_predict --cov-report=term-missing
```

Os testes automatizados utilizam dados artificiais para
evitar dependência de serviços externos durante a validação.

## ✅ Qualidade de código

Verificar problemas:

```bash
python -m ruff check .
```

Corrigir problemas automaticamente:

```bash
python -m ruff check . --fix
```

Formatar o código:

```bash
python -m ruff format .
```

Verificar a formatação:

```bash
python -m ruff format --check .
```

## 📓 Notebooks

Executar:

```bash
jupyter lab
```

Ordem inicial:

1. 01_data_exploration.ipynb
2. 02_data_preprocessing.ipynb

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
- [ ] Engenharia de características.
- [ ] Implementação dos modelos de Machine Learning.
- [ ] Implementação dos modelos de Deep Learning.
- [ ] Avaliação e comparação dos modelos.
- [ ] Interface de previsão.
- [ ] Documentação final.

## ⚠️ Limitações e ética

O futebol possui um elevado grau de imprevisibilidade.

As previsões geradas pelo sistema dependerão da qualidade,
representatividade e disponibilidade dos dados utilizados.

O dataset selecionado não contém todas as informações que
podem influenciar o resultado de uma partida, como lesões,
escalações e acontecimentos inesperados.

O projeto possui finalidade acadêmica e experimental e não
deve ser utilizado como garantia de resultados ou recomendação
de apostas esportivas.

## 📚 Documentação

- [Escopo do projeto](docs/escopo.md)
- [Análise dos dados](docs/analise-dos-dados.md)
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