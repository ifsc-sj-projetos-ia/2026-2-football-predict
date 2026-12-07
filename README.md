# ⚽ FootballPredict AI

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow-orange)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-green)
![CI](https://github.com/ifsc-sj-projetos-ia/2026-2-football-predict/actions/workflows/ci.yml/badge.svg)

Projeto acadêmico desenvolvido na disciplina de Introdução à
Ciência de Dados e Aprendizado de Máquina (ICD), do curso de
Análise e Desenvolvimento de Sistemas do IFSC — Campus São José.

**Autor:** Victor Blum.

## 📌 Sobre o projeto

O FootballPredict AI é um sistema de Inteligência Artificial
voltado à previsão de resultados de partidas de futebol.

O projeto utiliza dados históricos do Campeonato Brasileiro
Série A para construir indicadores esportivos e comparar
algoritmos tradicionais de Machine Learning, redes neurais
e estratégias adicionais de melhoria das previsões.

O sistema estima probabilidades para três resultados:

- Vitória do mandante.
- Empate.
- Vitória do visitante.

A aplicação permite realizar previsões retrospectivas,
simulações hipotéticas, análises esportivas e comparações
entre os modelos avaliados.

Na prática, o protótipo ajuda a comparar estimativas de
resultados e a avaliar se modelos mais complexos oferecem
ganhos em relação a uma referência simples baseada em Elo.
As probabilidades são experimentais e não representam
garantias de resultados.

## 🎯 Objetivos

- Explorar e preparar dados históricos de futebol.
- Construir características esportivas sem vazamento temporal.
- Implementar e comparar modelos de Machine Learning.
- Investigar modelos de Deep Learning.
- Avaliar estratégias de calibração e balanceamento.
- Investigar a dificuldade de classificação dos empates.
- Disponibilizar um protótipo interativo.
- Garantir a reprodutibilidade dos experimentos.

### Pergunta de pesquisa

Modelos de Deep Learning que consideram informações
históricas e sequenciais conseguem prever resultados
de futebol com melhor desempenho que os modelos
tradicionais de Machine Learning?

## 🚀 Executar o protótipo

A aplicação utiliza os modelos congelados durante
a avaliação final.

Não é necessário repetir o treinamento para utilizar
a interface.

### 1. Pré-requisitos

- Python 3.12.
- Git.
- pip.

### 2. Clonar o repositório

```bash
git clone https://github.com/ifsc-sj-projetos-ia/2026-2-football-predict.git

cd 2026-2-football-predict
```

### 3. Criar o ambiente virtual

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

### 4. Instalar as dependências

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-deep-learning.txt
python -m pip check
```

### 5. Preparar o histórico esportivo

```bash
python -m football_predict.data_collection
python -m football_predict.data_preprocessing
```

O dataset processado será armazenado em:

`data/processed/matches_clean.csv`

A versão da fonte permanece fixada para garantir
a consistência do histórico.

### 6. Instalar os modelos treinados

Obtenha o arquivo `footballpredict-models-v1.zip` na
área de Releases do repositório:

https://github.com/ifsc-sj-projetos-ia/2026-2-football-predict/releases

Armazene o arquivo no diretório `tmp/`.

Execute:

```bash
python -m football_predict.model_bundle \
    install tmp/footballpredict-models-v1.zip
```

O pacote contém os artefatos utilizados na avaliação final.

Os identificadores SHA-256 são verificados antes da instalação.

Caso os modelos originais já estejam disponíveis localmente,
essa etapa pode ser ignorada.

Os modelos devem ser obtidos exclusivamente de uma
fonte confiável.

### 7. Iniciar a aplicação

```bash
python -m streamlit run app/streamlit_app.py
```

Endereço padrão:

http://localhost:8501

### URL temporária da demonstração

[Abrir o FootballPredict AI](https://knowledge-paperbacks-beautiful-proposal.trycloudflare.com)

Esse endereço foi gerado por um Cloudflare Quick Tunnel. Ele só
funciona enquanto a aplicação Streamlit e o túnel estiverem em
execução no computador de origem. Se o túnel for reiniciado, uma
nova URL será gerada e este link precisará ser atualizado.

### Demonstração online

O app pode ser publicado gratuitamente no
[Streamlit Community Cloud](https://share.streamlit.io/),
usando este repositório público no GitHub. O GitHub Pages
não executa a aplicação Python e seus modelos.

Na tela de criação do app, informe:

| Campo | Valor |
| --- | --- |
| Repositório | `ifsc-sj-projetos-ia/2026-2-football-predict` |
| Branch | `main` |
| Arquivo principal | `app/cloud_app.py` |
| Versão do Python | `3.12` |

O arquivo `app/requirements.txt` instala as dependências da
interface. Na primeira abertura, a aplicação baixa a versão
fixada do dataset e o pacote de modelos da Release `1.0.0`,
verifica suas identidades e prepara os arquivos locais. Nenhum
modelo é treinado durante a demonstração. O primeiro acesso
pode levar mais tempo; depois, compartilhe o endereço gerado
com as pessoas que assistirão à apresentação. Abra o link e
teste uma previsão pouco antes da apresentação, pois o serviço
pode suspender apps sem tráfego.

Se a criação do app retornar um erro de restrição de acesso OAuth
da organização, solicite ao proprietário da organização que aprove
o aplicativo OAuth **Streamlit** no GitHub, em **Settings →
Third-party Access → OAuth app policy**. Quem não administra a
organização pode solicitar esse acesso nas configurações do
aplicativo autorizado em sua conta GitHub.

Para demonstrar sem depender dessa aprovação, crie um fork público
do repositório na sua conta GitHub e use o endereço do fork no campo
**Repositório**. Mantenha `main` e `app/cloud_app.py` nos demais
campos. O código continuará obtendo os modelos da Release pública
do projeto original.

## 🖥 Interface

| Página | Funcionalidades |
| --- | --- |
| Início | Apresentação do projeto e métricas gerais. |
| Previsão de partidas | Seleção das equipes, probabilidades e comparação dos modelos. |
| Análise das equipes | Elo, histórico, aproveitamento e confrontos diretos. |
| Desempenho da IA | Métricas, matrizes de confusão e gráficos dos experimentos. |

### Modalidades

- Partida histórica registrada entre 2023 e 2025.
- Simulação hipotética dentro de uma temporada histórica.

As características são calculadas antes da data selecionada.

O placar verdadeiro não é utilizado como entrada do modelo.

O histórico termina em dezembro de 2025. A aplicação
não apresenta previsões atualizadas de partidas de 2026.

Mais informações:

[Documentação do dashboard](docs/dashboard.md)

## 📊 Dataset

O projeto utiliza dados históricos disponibilizados no
repositório brasileirao, mantido por William Nilson de Amorim.

Fonte:

https://github.com/williamorim/brasileirao

| Informação | Valor |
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

O período de 2006 a 2025 foi escolhido por considerar
o formato de 20 equipes da competição.

As temporadas anteriores poderão ser investigadas
em experimentos futuros.

### Preparação dos dados

- Seleção do período histórico.
- Padronização das variáveis.
- Conversão dos tipos de dados.
- Remoção de duplicatas.
- Separação dos placares.
- Criação da variável alvo.
- Ordenação cronológica.
- Validação da integridade das temporadas.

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

Nos experimentos adicionais, a validação foi subdividida:

- Ajustes adicionais: 2020 e 2021.
- Seleção: 2022.

Os modelos originais já utilizaram a validação completa.
Portanto, a seleção de 2022 não representa uma avaliação
completamente independente.

Mais informações:

- [Dados do projeto](data/README.md)
- [Análise dos dados](docs/analise-dos-dados.md)

## 📉 Análise exploratória

A análise utilizada para orientar a modelagem considera
somente os dados de treinamento.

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

Os indicadores são calculados antes de cada partida.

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
| Comparação | Diferenças de desempenho entre as equipes. |

### Dados tabulares

| Informação | Quantidade |
| --- | ---: |
| Características numéricas | 95 |
| Colunas de identificação | 5 |
| Variável alvo | 1 |
| Total de colunas | 101 |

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

Os hiperparâmetros foram selecionados pelo menor
Log Loss no conjunto de validação.

### Deep Learning

| Modelo | Entradas |
| --- | --- |
| MLP | Características tabulares. |
| LSTM | Sequências históricas das equipes. |
| LSTM híbrida | Características tabulares e sequenciais. |

As redes utilizam TensorFlow e Keras, com otimizador
Adam, Dropout, regularização L2 e Early Stopping.

### Experimentos adicionais

- Baseline baseado em Elo Rating.
- Pesos balanceados para as classes.
- Redução das características de confrontos diretos.
- Ensemble de classificadores.
- Calibração por temperatura.
- Política alternativa de decisão.
- Importância por permutação de grupos.

Ao todo, foram avaliados 22 candidatos derivados
de 14 modelos físicos.

## 📈 Resultados

### Validação original — 2020 a 2022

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

### Seleção final — 2022

Após os experimentos adicionais, o XGBoost foi
selecionado pelo menor Log Loss na temporada de 2022.

A seleção foi congelada antes do acesso ao conjunto de teste.

### Avaliação final — 2023 a 2025

| Modelo | Accuracy | F1 Macro | Log Loss |
| --- | ---: | ---: | ---: |
| Dummy prior | 0,4816 | 0,2167 | 1,0534 |
| Baseline Elo | 0,4991 | 0,3079 | 1,0213 |
| XGBoost selecionado | 0,4965 | 0,3512 | 1,0246 |

O XGBoost apresentou redução de aproximadamente 2,73%
no Log Loss em relação ao Dummy prior.

Entretanto, o baseline Elo apresentou menor Log Loss
no conjunto de teste.

O XGBoost foi mantido como modelo principal, respeitando
a seleção realizada antes da avaliação final.

As diferenças não foram submetidas a testes formais
de significância estatística.

### Política de decisão

O multiplicador de empate selecionado foi 1,5.

| Indicador | Original | Alternativa |
| --- | ---: | ---: |
| Acurácia | 49,65% | 48,16% |
| F1 Macro | 0,3512 | 0,4086 |
| Precisão de empates | 33,33% | 31,78% |
| Recall de empates | 2,01% | 27,52% |
| Empates acertados | 6 | 82 |
| Log Loss | 1,0246 | 1,0246 |

A política alternativa melhorou o equilíbrio da classificação
sem modificar as probabilidades originais.

### Desempenho por temporada

Resultados do XGBoost utilizando a política padrão:

| Temporada | Acurácia | F1 Macro | Log Loss |
| --- | ---: | ---: | ---: |
| 2023 | 46,05% | 0,3257 | 1,0442 |
| 2024 | 50,26% | 0,3548 | 1,0256 |
| 2025 | 52,63% | 0,3721 | 1,0040 |

### Conclusões

- Os modelos aprenderam informações úteis em relação ao Dummy prior.
- Modelos mais complexos não garantem melhores previsões.
- O Elo apresentou desempenho probabilístico competitivo.
- As redes neurais não superaram os melhores classificadores
  tradicionais nos experimentos realizados.
- A política alternativa melhorou o recall de empates
  e o F1 Macro.
- Novas fontes de dados poderão ser investigadas futuramente.

### Relatórios

- [Validação de Machine Learning](reports/ml/validation_results.json)
- [Validação de Deep Learning](reports/dl/validation_results.json)
- [Seleção dos modelos](reports/evaluation/selection.json)
- [Avaliação final](reports/evaluation/test_results.json)

### Visualizações finais

- [Comparação do Log Loss](reports/evaluation/figures/log_loss_comparison.png)
- [Importância das características](reports/evaluation/figures/feature_importance.png)
- [Políticas de decisão](reports/evaluation/figures/decision_policy.png)
- [Matriz de confusão](reports/evaluation/figures/confusion_matrix.png)
- [Calibração](reports/evaluation/figures/calibration.png)
- [Desempenho por temporada](reports/evaluation/figures/season_performance.png)

As visualizações também estão disponíveis no dashboard.

## 🔒 Prevenção de vazamento de dados

Somente resultados anteriores à data de referência
são utilizados na construção das características.

Os resultados de uma mesma data são incorporados somente
após a construção das características daquele dia.

A divisão dos dados respeita a ordem cronológica.

Os normalizadores são ajustados exclusivamente
sobre os dados de treinamento.

O conjunto de teste foi acessado após o congelamento
da seleção dos modelos.

Não foram realizados novos ajustes com base no teste.

A aplicação reutiliza os mesmos contratos de características
e os modelos congelados.

## 🛠 Tecnologias

| Tecnologia | Finalidade |
| --- | --- |
| Python | Linguagem principal. |
| Pandas | Manipulação dos dados. |
| NumPy | Operações numéricas. |
| Scikit-learn | Machine Learning e métricas. |
| XGBoost | Gradient Boosting. |
| TensorFlow/Keras | Deep Learning. |
| TensorBoard | Monitoramento dos treinamentos. |
| Matplotlib e Seaborn | Visualizações estatísticas. |
| Plotly | Gráficos interativos. |
| Streamlit | Interface web. |
| Joblib | Persistência dos modelos tradicionais. |
| Jupyter | Documentação dos experimentos. |
| Pytest | Testes automatizados. |
| Ruff | Qualidade e formatação. |
| GitHub Actions | Integração contínua. |

## 📂 Estrutura do projeto

```text
2026-2-football-predict/
├── .github/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── logs/
├── models/
│   ├── ml/
│   ├── dl/
│   └── evaluation/
├── notebooks/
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
│       ├── model_evaluation.py
│       ├── prediction_features.py
│       ├── prediction_service.py
│       └── model_bundle.py
├── tests/
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-deep-learning.txt
├── README.md
└── LICENSE
```

Os datasets, modelos e logs não são versionados diretamente.

Os relatórios e gráficos são versionados.

Os modelos congelados são distribuídos separadamente.

## 🔁 Reproduzir os experimentos

A execução do protótipo não exige novos treinamentos.

Para reproduzir os experimentos acadêmicos, prepare
os dados e características:

```bash
python -m football_predict.data_collection
python -m football_predict.data_preprocessing
python -m football_predict.data_exploration
python -m football_predict.feature_dataset
```

Os experimentos devem ser executados em diretórios
separados para preservar os modelos e relatórios originais.

```bash
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp

from football_predict.ml_training import train_models
from football_predict.dl_training import train_deep_learning_models
from football_predict.model_evaluation import (
    prepare_selection,
    evaluate_frozen_models,
)

Path("tmp").mkdir(exist_ok=True)

root = Path(
    mkdtemp(
        prefix="reproduction-",
        dir="tmp",
    )
)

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

print("Experimentos reproduzidos em:", root)
PY
```

A reprodução não modifica os modelos congelados.

Diferenças entre ambientes computacionais podem produzir
pequenas variações numéricas ou artefatos diferentes.

A reprodução não deve ser utilizada para selecionar
novas estratégias com base nos resultados do teste.

### Exportar os modelos congelados

```bash
python -m football_predict.model_bundle \
    export tmp/footballpredict-models-v1.zip
```

O pacote inclui somente os arquivos correspondentes
aos identificadores registrados no relatório de seleção.

### TensorBoard

Para visualizar os logs do treinamento original:

```bash
python -m tensorboard.main --logdir logs/tensorboard
```

Endereço padrão:

http://localhost:6006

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

Os testes automatizados utilizam dados artificiais
e modelos temporários.

As validações incluem:

- Integridade e preparação dos dados.
- Engenharia de características.
- Prevenção de vazamento temporal.
- Métricas e treinamento dos classificadores.
- Redes neurais, máscaras e persistência.
- Seleção e avaliação dos modelos.
- Geração de características para previsão.
- Integridade e distribuição dos artefatos.
- Inferência de modelos.
- Funcionamento da interface.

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

Os seis notebooks documentam a exploração,
preparação e experimentação do projeto.

| Notebook | Finalidade |
| --- | --- |
| 01_data_exploration.ipynb | Exploração inicial. |
| 02_data_preprocessing.ipynb | Preparação dos dados. |
| 03_feature_engineering.ipynb | Construção das características. |
| 04_machine_learning.ipynb | Modelos tradicionais. |
| 05_deep_learning.ipynb | Redes neurais. |
| 06_model_evaluation.ipynb | Avaliação final. |

O notebook de avaliação preserva as tabelas e gráficos
para consulta diretamente pelo GitHub.

- [Documentação dos notebooks](notebooks/README.md)
- [Notebook de avaliação final](notebooks/06_model_evaluation.ipynb)

## 🗓 Cronograma

| Semana | Atividades |
| --- | --- |
| 1 | Estruturação, coleta e exploração dos dados. |
| 2 | Engenharia de características e Machine Learning. |
| 3 | Deep Learning, experimentos e avaliação. |
| 4 | Interface, testes, documentação e apresentação. |

## 📋 Status do projeto

- [x] Estrutura inicial.
- [x] Coleta dos dados.
- [x] Análise exploratória.
- [x] Preparação dos dados.
- [x] Engenharia de características.
- [x] Modelos de Machine Learning.
- [x] Modelos de Deep Learning.
- [x] Experimentos adicionais.
- [x] Avaliação final.
- [x] Interface de previsão.
- [x] Análise interativa das equipes.
- [x] Comparação visual dos modelos.
- [x] Mecanismo de distribuição dos modelos.
- [x] Relatório acadêmico final.
- [x] Material de apresentação e roteiro.

## 🔮 Expansões futuras

| Expansão | Objetivo |
| --- | --- |
| Histórico atualizado | Incorporar temporadas mais recentes. |
| Estatísticas avançadas | Adicionar finalizações, posse de bola e outros indicadores. |
| Outras competições | Ampliar o histórico das equipes. |
| Aperfeiçoamento do Elo | Investigar novas configurações do rating. |
| Seleção de características | Investigar redundâncias entre variáveis. |
| Elencos e jogadores | Considerar informações individuais. |
| Histórico ampliado | Incorporar temporadas de 2003 a 2005. |
| Modelo de Poisson | Estimar probabilidades a partir da distribuição de gols. |
| Simulação de campeonatos | Investigar possíveis classificações futuras. |
| CNN 1D | Experimentar outra arquitetura sequencial. |
| Visão computacional | Extrair informações de imagens e vídeos. |

A integração depende da qualidade, disponibilidade
e condições de licenciamento das fontes.

Novos experimentos deverão utilizar uma estratégia
de avaliação independente dos resultados de teste já conhecidos.

## ⚠️ Limitações e ética

O futebol possui elevado grau de imprevisibilidade.

As previsões dependem da qualidade e representatividade
dos dados disponíveis.

O dataset não contém todas as informações relevantes,
como lesões, escalações e acontecimentos inesperados.

O histórico considera exclusivamente partidas da Série A
e termina em dezembro de 2025.

Os indicadores de classificação não contemplam
eventuais punições administrativas.

A quantidade de exemplos limita a complexidade dos modelos.

A política alternativa de decisão pode selecionar uma
classe diferente da classe com maior probabilidade.

O baseline Elo apresentou melhor Log Loss no teste final.

As diferenças entre modelos não foram submetidas
a testes formais de significância estatística.

O projeto possui finalidade acadêmica e experimental.

As previsões não representam garantias de resultados
nem recomendações de apostas esportivas.

## 🎓 Entrega acadêmica

O FootballPredict AI possui uma versão funcional concluída,
com os modelos avaliados, a interface interativa e a
documentação dos experimentos.

### Documentos da entrega

| Documento | Arquivo |
| --- | --- |
| Relatório acadêmico | [PDF](docs/entrega/relatorio.pdf) |
| Apresentação | [PowerPoint](docs/entrega/apresentacao.pptx) |
| Apresentação em PDF | [PDF](docs/entrega/apresentacao.pdf) |
| Roteiro de apresentação | [Markdown](docs/entrega/roteiro-apresentacao.md) |

O relatório possui três páginas e apresenta o problema,
o escopo, a metodologia, os resultados, a análise ética
e as limitações do projeto.

A apresentação foi planejada para aproximadamente
13 minutos, incluindo a demonstração da aplicação.

### Evidências visuais

#### Página inicial

![Página inicial](docs/entrega/imagens/inicio.png)

#### Previsão de partidas

![Previsão de partidas](docs/entrega/imagens/previsao.png)

#### Política alternativa de decisão

[Visualizar política alternativa](docs/entrega/imagens/politica-alternativa.png)

#### Análise das equipes

[Visualizar análise das equipes](docs/entrega/imagens/analise-equipes.png)

#### Desempenho da Inteligência Artificial

[Visualizar desempenho da IA](docs/entrega/imagens/desempenho-ia.png)

### Qualidade da implementação

| Indicador | Resultado |
| --- | ---: |
| Testes automatizados aprovados no PR #7 | 308 |
| Cobertura combinada do pacote Python | 93% |
| Testes com falha | 0 |
| Candidatos avaliados | 22 |
| Modelos físicos | 14 |
| Partidas utilizadas no teste final | 1140 |

A cobertura considera instruções e decisões
do pacote football_predict.

Os relatórios da avaliação final permanecem
preservados.

### Distribuição dos modelos

Os modelos congelados podem ser obtidos na seção
[Releases](https://github.com/ifsc-sj-projetos-ia/2026-2-football-predict/releases)
do repositório.

A instalação utiliza o pacote de modelos com
verificação de integridade por SHA-256.

Não é necessário realizar novos treinamentos
para executar o protótipo.

### Encerramento do escopo

As funcionalidades obrigatórias do projeto
foram implementadas.

As expansões listadas neste README representam
possibilidades de trabalhos futuros e não
constituem pendências da primeira versão.


## 📚 Documentação

- [Escopo do projeto](docs/escopo.md)
- [Análise dos dados](docs/analise-dos-dados.md)
- [Engenharia de características](docs/engenharia-de-caracteristicas.md)
- [Machine Learning](docs/machine-learning.md)
- [Deep Learning](docs/deep-learning.md)
- [Avaliação dos modelos](docs/avaliacao-dos-modelos.md)
- [Dashboard](docs/dashboard.md)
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
