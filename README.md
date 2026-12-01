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

## 📊 Dados

O dataset definitivo será selecionado durante a etapa de
coleta e análise exploratória.

Serão priorizadas fontes públicas de dados históricos
de campeonatos de futebol.

As características planejadas incluem:

- Resultados recentes.
- Gols marcados e sofridos.
- Aproveitamento das equipes.
- Mando de campo.
- Histórico de confrontos.
- Elo Rating.
- Posição na classificação.
- Dias de descanso.

A disponibilidade das características dependerá da fonte
de dados escolhida.

Mais informações estão disponíveis em
[Dados do projeto](data/README.md).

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

Ainda não disponíveis.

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
│   ├── workflows/
│   └── pull_request_template.md
├── app/
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── docs/
├── models/
├── notebooks/
├── reports/
├── src/
│   └── football_predict/
├── tests/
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
```

Verificar possíveis conflitos:

```bash
python -m pip check
```

### 4. Instalar dependências de Deep Learning (opcional)

```bash
python -m pip install -r requirements-deep-learning.txt
```

### 5. Executar a aplicação

```bash
python -m streamlit run app/streamlit_app.py
```

A aplicação estará disponível, por padrão, no endereço:

http://localhost:8501

Atualmente, a aplicação apresenta a interface inicial do projeto.
As funcionalidades de previsão serão implementadas nas próximas etapas.

## 🧪 Testes

Para executar os testes automatizados:

```bash
python -m pytest
```

Para executar os testes detalhadamente:

```bash
python -m pytest -v
```

Para verificar a cobertura de testes do pacote principal:

```bash
python -m pytest --cov=football_predict --cov-report=term-missing
```

## ✅ Qualidade de código

Verificar problemas de código:

```bash
python -m ruff check .
```

Corrigir problemas que possuem correção automática:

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

Para executar os notebooks localmente:

```bash
jupyter lab
```

Os notebooks também poderão ser utilizados no Google Colab,
especialmente para experimentos com redes neurais.

## 🗓 Cronograma

| Semana | Atividades |
| --- | --- |
| 1 | Estruturação, coleta e exploração dos dados. |
| 2 | Engenharia de características e Machine Learning. |
| 3 | Deep Learning, experimentos e avaliação. |
| 4 | Interface, testes, documentação e apresentação. |

## 📋 Status do projeto

- [x] Estrutura inicial do projeto.
- [ ] Coleta dos dados.
- [ ] Análise exploratória.
- [ ] Preparação dos dados.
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

O projeto possui finalidade acadêmica e experimental e não
deve ser utilizado como garantia de resultados ou recomendação
de apostas esportivas.

## 📚 Documentação

- [Escopo do projeto](docs/escopo.md)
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

Os dados de terceiros permanecem sujeitos às suas
respectivas condições de licenciamento.