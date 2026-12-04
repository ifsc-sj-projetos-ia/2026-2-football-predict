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

O projeto compara modelos tradicionais de Machine Learning,
redes neurais e estratégias adicionais de melhoria das
previsões probabilísticas.

As classes de classificação são:

- Vitória do mandante.
- Empate.
- Vitória do visitante.

## 🎯 Objetivos

- Analisar dados históricos de futebol.
- Construir indicadores esportivos.
- Implementar algoritmos de classificação.
- Comparar Machine Learning e Deep Learning.
- Investigar estratégias de melhoria das previsões.
- Avaliar a qualidade das probabilidades.
- Garantir a reprodutibilidade dos experimentos.
- Disponibilizar uma interface interativa.
- Investigar o impacto de novas fontes de informação.

## 📊 Dataset

O projeto utiliza dados históricos do Campeonato Brasileiro
Série A, disponibilizados no repositório brasileirao,
mantido por William Nilson de Amorim.

Fonte:

https://github.com/williamorim/brasileirao

### Informações do dataset

| Característica | Informação |
| --- | --- |
| Campeonato | Campeonato Brasileiro Série A |
| Temporadas | 2006–2025 |
| Quantidade de temporadas | 20 |
| Registros selecionados | 7600 |
| Partidas únicas | 7599 |
| Equipes distintas | 43 |
| Formato original | CSV |

### Versão da fonte

`95e92fe36aa9cef4e89c2a0b1bf5a6f2cadb3e51`

A versão da fonte foi fixada para garantir a reprodutibilidade.

### Seleção do período

O período de 2006 a 2025 foi escolhido por considerar
o formato de 20 equipes do Campeonato Brasileiro Série A.

As temporadas anteriores poderão ser incorporadas
em experimentos futuros.

### Preparação dos dados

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

Nos experimentos adicionais, a validação é subdividida:

- Ajustes: temporadas de 2020 e 2021.
- Seleção: temporada de 2022.

Mais informações:

- [Dados do projeto](data/README.md)
- [Análise dos dados](docs/analise-dos-dados.md)

## 📉 Análise exploratória

A análise exploratória que orientou a modelagem considera
somente os dados de treinamento.

### Estatísticas do treinamento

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

## ⚙️ Engenharia de características

Os dados históricos são transformados em indicadores
calculados antes de cada partida.

| Grupo | Características |
| --- | --- |
| Elo Rating | Força histórica das equipes. |
| Desempenho recente | Últimas 3, 5 e 10 partidas. |
| Poder ofensivo | Média de gols marcados. |
| Poder defensivo | Média de gols sofridos. |
| Mando de campo | Desempenho em casa e fora. |
| Confrontos diretos | Últimos cinco confrontos. |
| Classificação | Pontuação e posição acumulada. |
| Calendário | Intervalo desde a última partida registrada. |
| Comparação | Diferenças de desempenho entre equipes. |

### Dados tabulares

| Informação | Quantidade |
| --- | ---: |
| Características numéricas | 95 |
| Colunas de identificação | 5 |
| Variável alvo | 1 |
| Total de colunas | 101 |

Os nomes das equipes são preservados como metadados.

### Dados sequenciais

Cada equipe possui uma sequência de até 10 partidas anteriores.

As características sequenciais são:

- Gols marcados.
- Gols sofridos.
- Pontos conquistados.
- Indicador de mando de campo.

Máscaras booleanas distinguem partidas reais do preenchimento.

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

São experimentadas dez configurações originais.

A melhor configuração de cada família é selecionada
utilizando o menor Log Loss na validação.

### Deep Learning

| Modelo | Entradas |
| --- | --- |
| MLP | Características tabulares. |
| LSTM | Sequências históricas das equipes. |
| LSTM híbrida | Características tabulares e sequenciais. |

As redes utilizam TensorFlow e Keras.

O treinamento considera:

- Otimizador Adam.
- Sparse Categorical Crossentropy.
- Dropout.
- Regularização L2.
- Early Stopping.
- TensorBoard.

### Experimentos adicionais

| Experimento | Objetivo |
| --- | --- |
| Baseline Elo | Comparar com uma referência esportiva. |
| Pesos balanceados | Investigar o desempenho por classe. |
| Redução de características | Avaliar a contribuição dos confrontos diretos. |
| Ensemble | Combinar probabilidades de três modelos. |
| Calibração por temperatura | Investigar a qualidade probabilística. |
| Política de decisão | Investigar a classificação de empates. |
| Importância por permutação | Avaliar grupos de características. |

São avaliados 22 candidatos, incluindo modelos originais,
modelos adicionais e transformações de probabilidades.

## 📈 Resultados

### Resultados preliminares

Os resultados abaixo correspondem à validação original
das temporadas de 2020 a 2022.

| Modelo | Accuracy | F1 Macro | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0,4640 | 0,2767 | 1,0355 | 0,6236 |
| XGBoost | 0,4798 | 0,3425 | 1,0367 | 0,6252 |
| LSTM híbrida | 0,4632 | 0,3048 | 1,0370 | 0,6232 |
| LSTM | 0,4535 | 0,2284 | 1,0410 | 0,6270 |
| MLP | 0,4605 | 0,3018 | 1,0423 | 0,6273 |
| Árvore de Decisão | 0,4684 | 0,3211 | 1,0446 | 0,6301 |
| Regressão Logística | 0,4719 | 0,3378 | 1,0477 | 0,6333 |
| Dummy prior | 0,4500 | 0,2069 | 1,0741 | 0,6499 |
| Dummy most frequent | 0,4500 | 0,2069 | 19,8240 | 1,1000 |

O Random Forest apresentou o menor Log Loss entre
os modelos originais.

O XGBoost apresentou a maior acurácia e F1 Macro.

A LSTM híbrida apresentou o menor Brier Score.

Os experimentos identificaram dificuldades relevantes
na classificação de partidas empatadas.

### Avaliação final

Os candidatos adicionais foram avaliados antes da abertura
do conjunto de teste.

A escolha final foi congelada na temporada de 2022.

Os modelos foram avaliados nas temporadas de 2023 a 2025
sem realizar novos treinamentos.

Os resultados completos estão disponíveis em:

- [Validação de Machine Learning](reports/ml/validation_results.json)
- [Validação de Deep Learning](reports/dl/validation_results.json)
- [Seleção dos modelos](reports/evaluation/selection.json)
- [Resultados finais](reports/evaluation/test_results.json)

O modelo selecionado é identificado no relatório de seleção.

Os resultados do teste não alteram essa escolha.

### Principais resultados do teste final

O XGBoost foi selecionado pelo menor Log Loss na temporada
de 2022, antes do acesso ao conjunto de teste.

A avaliação final considerou 1140 partidas das temporadas
de 2023 a 2025.

| Modelo | Accuracy | F1 Macro | Log Loss |
| --- | ---: | ---: | ---: |
| Dummy prior | 0,4816 | 0,2167 | 1,0534 |
| Baseline Elo | 0,4991 | 0,3079 | 1,0213 |
| XGBoost selecionado | 0,4965 | 0,3512 | 1,0246 |

O XGBoost apresentou uma redução de aproximadamente 2,73%
no Log Loss em relação ao Dummy prior.

Entretanto, o baseline baseado exclusivamente na diferença
de Elo apresentou um Log Loss ligeiramente inferior ao
XGBoost no teste final.

O XGBoost foi preservado como modelo selecionado, respeitando
a decisão registrada antes da abertura do conjunto de teste.

As diferenças observadas não foram submetidas a testes
formais de significância estatística.

### Política de decisão

O multiplicador de empate selecionado na validação foi 1,5.

| Indicador | Original | Ajustado |
| --- | ---: | ---: |
| Accuracy | 49,65% | 48,16% |
| F1 Macro | 0,3512 | 0,4086 |
| Precisão de empates | 33,33% | 31,78% |
| Recall de empates | 2,01% | 27,52% |
| Empates acertados | 6 | 82 |
| Log Loss | 1,0246 | 1,0246 |

A política alternativa melhorou o F1 Macro e a identificação
de empates, com uma redução na acurácia geral.

As probabilidades originais permanecem inalteradas.

### Desempenho por temporada

Resultados do XGBoost utilizando a política padrão:

| Temporada | Accuracy | F1 Macro | Log Loss |
| --- | ---: | ---: | ---: |
| 2023 | 46,05% | 0,3257 | 1,0442 |
| 2024 | 50,26% | 0,3548 | 1,0256 |
| 2025 | 52,63% | 0,3721 | 1,0040 |

O desempenho apresentou melhora nas temporadas avaliadas,
mas isso não garante uma evolução semelhante em períodos
futuros.

### Conclusões experimentais

- Os modelos aprenderam informações úteis em relação ao Dummy prior.
- Modelos mais complexos não garantem melhores resultados.
- O baseline Elo apresentou desempenho probabilístico competitivo.
- As redes neurais experimentadas não superaram os melhores
  classificadores tradicionais em Log Loss.
- A política alternativa melhorou o equilíbrio entre as classes.
- Os resultados indicam a necessidade de investigar novas fontes
  de dados e características esportivas.
- O conjunto de teste não foi utilizado para novos ajustes.

### Métricas

- Accuracy.
- Balanced Accuracy.
- Precision Macro.
- Recall Macro.
- F1 Macro.
- Log Loss.
- Brier Score multiclasse.
- Matriz de confusão.
- Métricas individuais por classe.

O Log Loss é utilizado como métrica principal
de seleção probabilística.

### Visualizações finais

- [Comparação do Log Loss](reports/evaluation/figures/log_loss_comparison.png)
- [Importância das características](reports/evaluation/figures/feature_importance.png)
- [Políticas de decisão](reports/evaluation/figures/decision_policy.png)
- [Matriz de confusão](reports/evaluation/figures/confusion_matrix.png)
- [Calibração](reports/evaluation/figures/calibration.png)
- [Desempenho por temporada](reports/evaluation/figures/season_performance.png)

O notebook de avaliação reúne as tabelas e visualizações:

[Avaliação final dos modelos](notebooks/06_model_evaluation.ipynb)

## 🔒 Prevenção de vazamento de dados

Somente informações disponíveis antes da partida podem
ser utilizadas para prever seu resultado.

As características de todas as partidas de uma mesma data
são calculadas antes da incorporação dos resultados daquele dia.

A divisão respeita a ordem cronológica.

Os normalizadores são ajustados somente sobre o treinamento.

O conjunto de validação é utilizado para desenvolvimento
e seleção dos modelos.

O conjunto de teste é acessado somente após congelar
os candidatos e estratégias.

Os modelos originais utilizaram a validação completa de
2020 a 2022. Portanto, a seleção adicional de 2022 não
representa uma avaliação independente.

Os identificadores SHA-256 são utilizados para verificar
a correspondência entre dados, relatórios e modelos.

## 🛠 Tecnologias

| Tecnologia | Finalidade |
| --- | --- |
| Python | Linguagem principal. |
| Pandas | Manipulação de dados. |
| NumPy | Operações numéricas. |
| Scikit-learn | Machine Learning e avaliação. |
| XGBoost | Gradient Boosting. |
| TensorFlow/Keras | Deep Learning. |
| TensorBoard | Monitoramento de treinamentos. |
| Matplotlib | Visualização de dados. |
| Seaborn | Gráficos estatísticos. |
| Plotly | Gráficos interativos. |
| Streamlit | Interface web. |
| Joblib | Persistência de classificadores. |
| Jupyter | Documentação dos experimentos. |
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
│   └── processed/
├── docs/
├── logs/
│   └── tensorboard/
├── models/
│   ├── ml/
│   ├── dl/
│   └── evaluation/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_machine_learning.ipynb
│   ├── 05_deep_learning.ipynb
│   └── 06_model_evaluation.ipynb
├── reports/
│   ├── eda/
│   ├── ml/
│   ├── dl/
│   └── evaluation/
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
│       ├── dl_training.py
│       ├── evaluation_methods.py
│       └── model_evaluation.py
├── tests/
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-deep-learning.txt
├── README.md
└── LICENSE
```

Datasets, modelos treinados e logs são gerados localmente
e não são versionados no Git.

Relatórios e gráficos são versionados.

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

### 4. Coletar e preparar os dados

```bash
python -m football_predict.data_collection
python -m football_predict.data_preprocessing
python -m football_predict.data_exploration
python -m football_predict.feature_dataset
```

### 5. Treinamento original

Os experimentos originais foram realizados com:

```bash
python -m football_predict.ml_training
python -m football_predict.dl_training
```

Esses comandos produzem os modelos e relatórios originais.

Não execute esses comandos sobre os artefatos congelados
após concluir a avaliação final.

### 6. Seleção e avaliação original

A seleção foi realizada com:

```bash
python -m football_predict.model_evaluation select
```

O relatório de seleção foi registrado antes do acesso ao teste.

A avaliação final foi realizada com:

```bash
python -m football_predict.model_evaluation test
```

A implementação impede uma nova seleção ou sobrescrita
quando o relatório final já existe.

### 7. Reproduzir os experimentos separadamente

Para reproduzir os experimentos sem modificar os relatórios
versionados ou os artefatos originais, utilize um novo
diretório temporário.

Com os datasets já preparados:

```bash
python - <<'PY'
from pathlib import Path

from football_predict.ml_training import train_models
from football_predict.dl_training import train_deep_learning_models
from football_predict.model_evaluation import (
    prepare_selection,
    evaluate_frozen_models,
)

root = Path("tmp/reproduction")

models = root / "models"
reports = root / "reports"

ml_report = reports / "ml.json"
dl_report = reports / "dl.json"
selection = reports / "selection.json"
final = reports / "test_results.json"

train_models(
    models_dir=models / "ml",
    report_path=ml_report,
)

train_deep_learning_models(
    models_dir=models / "dl",
    report_path=dl_report,
    logs_dir=root / "logs",
)

prepare_selection(
    models_dir=models,
    ml_report_path=ml_report,
    dl_report_path=dl_report,
    selection_path=selection,
    final_path=final,
)

evaluate_frozen_models(
    models_dir=models,
    selection_path=selection,
    final_path=final,
)
PY
```

A reprodução não deve ser utilizada para escolher novas
estratégias com base nos resultados do teste reservado.

Diferenças entre ambientes podem produzir pequenas
variações numéricas ou arquivos serializados diferentes.

Os artefatos originais são necessários para reproduzir
exatamente a avaliação congelada.

### 8. Executar o TensorBoard

```bash
python -m tensorboard.main --logdir logs/tensorboard
```

Disponível por padrão em:

http://localhost:6006

### 9. Executar a aplicação

```bash
python -m streamlit run app/streamlit_app.py
```

Disponível por padrão em:

http://localhost:8501

A interface interativa de previsão será implementada
na próxima etapa.

## 🧪 Testes

Executar todos os testes:

```bash
python -m pytest -v
```

Verificar a cobertura:

```bash
python -m pytest \
    --cov=football_predict \
    --cov-branch \
    --cov-report=term-missing \
    --cov-report=html
```

Os testes utilizam dados artificiais e não dependem de
downloads externos ou dos modelos reais.

As validações incluem:

- Integridade dos dados.
- Prevenção de vazamento temporal.
- Alinhamento dos datasets.
- Métricas e probabilidades.
- Treinamento e persistência dos modelos.
- Máscaras e normalização das redes neurais.
- Calibração e ensemble.
- Políticas de decisão.
- Integridade dos artefatos.
- Independência da avaliação final.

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

Os seis notebooks documentam os experimentos do projeto.

O notebook de avaliação final preserva as tabelas e gráficos
para facilitar a consulta diretamente pelo GitHub.

Mais informações:

[Documentação dos notebooks](notebooks/README.md)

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
- [x] Modelos de Machine Learning.
- [x] Modelos de Deep Learning.
- [x] Experimentos adicionais.
- [x] Avaliação final dos modelos.
- [ ] Interface de previsão.
- [ ] Relatório acadêmico final.
- [ ] Apresentação.

## 🔮 Expansões futuras

| Expansão | Objetivo |
| --- | --- |
| Histórico ampliado | Incluir temporadas de 2003 a 2005. |
| Estatísticas avançadas | Incorporar finalizações, posse de bola e outros indicadores. |
| Outras competições | Considerar o histórico em outros campeonatos. |
| Dados dos elencos | Adicionar informações de jogadores e treinadores. |
| Avaliação enriquecida | Comparar modelos com novas fontes de informação. |
| Modelo de Poisson | Estimar probabilidades a partir da distribuição de gols. |
| Simulação | Estimar classificações e resultados futuros. |
| CNN 1D | Investigar outra arquitetura sequencial. |
| Visão computacional | Extrair informações de imagens e vídeos. |

A integração depende da qualidade, disponibilidade
e condições de licenciamento das fontes.

As expansões não fazem parte dos requisitos obrigatórios
da primeira versão.

## ⚠️ Limitações e ética

O futebol possui elevado grau de imprevisibilidade.

As previsões dependem da qualidade e representatividade
dos dados disponíveis.

O dataset não contém todas as informações relevantes,
como lesões, escalações e acontecimentos inesperados.

O histórico considera somente partidas da Série A.

A quantidade de exemplos limita a complexidade dos modelos.

O desempenho pode variar entre temporadas.

A calibração não garante probabilidades perfeitas.

A política de decisão pode apresentar uma classe diferente
daquela que possui a maior probabilidade.

As probabilidades devem ser apresentadas sem alterações
indevidas e com suas respectivas limitações.

As diferenças entre modelos não foram submetidas a uma
análise formal de significância estatística.

O projeto possui finalidade acadêmica e experimental e não
deve ser utilizado como garantia de resultados ou recomendação
de apostas esportivas.

## 📚 Documentação

- [Escopo do projeto](docs/escopo.md)
- [Análise dos dados](docs/analise-dos-dados.md)
- [Engenharia de características](docs/engenharia-de-caracteristicas.md)
- [Machine Learning](docs/machine-learning.md)
- [Deep Learning](docs/deep-learning.md)
- [Avaliação dos modelos](docs/avaliacao-dos-modelos.md)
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

Consulte o arquivo [LICENSE](LICENSE).

Os dados de terceiros permanecem sujeitos às respectivas
condições de licenciamento e utilização.