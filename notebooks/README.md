# Notebooks

Os notebooks documentam as análises e os experimentos
realizados no FootballPredict AI.

As funcionalidades reutilizáveis permanecem no pacote
football_predict, dentro de src/.

## Notebooks do projeto

| Notebook | Finalidade |
| --- | --- |
| 01_data_exploration.ipynb | Exploração dos dados originais. |
| 02_data_preprocessing.ipynb | Preparação e análise dos dados limpos. |
| 03_feature_engineering.ipynb | Construção das características históricas. |
| 04_machine_learning.ipynb | Treinamento dos classificadores tradicionais. |
| 05_deep_learning.ipynb | Experimentos com redes neurais. |
| 06_model_evaluation.ipynb | Comparação e avaliação final dos modelos. |

## Execução local

Ativar o ambiente virtual:

```bash
source .venv/bin/activate
```

Instalar as dependências:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-deep-learning.txt
```

Executar:

```bash
jupyter lab
```

## Ordem original dos experimentos

1. 01_data_exploration.ipynb
2. 02_data_preprocessing.ipynb
3. 03_feature_engineering.ipynb
4. 04_machine_learning.ipynb
5. 05_deep_learning.ipynb
6. 06_model_evaluation.ipynb

Os notebooks anteriores podem realizar processamento
de dados ou treinamento de modelos.

Após a avaliação final, novas execuções de treinamento
devem utilizar diretórios separados para evitar modificar
os artefatos associados à seleção congelada.

## Dataset utilizado

Campeonato Brasileiro Série A, temporadas de 2006 a 2025.

Fonte:

https://github.com/williamorim/brasileirao

## Relatórios

- [Auditoria dos dados](../reports/data_audit.json)
- [Auditoria das características](../reports/features_audit.json)
- [Machine Learning](../reports/ml/validation_results.json)
- [Deep Learning](../reports/dl/validation_results.json)
- [Seleção dos modelos](../reports/evaluation/selection.json)
- [Avaliação final](../reports/evaluation/test_results.json)

## Notebook de avaliação final

O notebook 06_model_evaluation.ipynb utiliza exclusivamente
os relatórios já produzidos.

Não realiza novos treinamentos ou seleção de modelos.

As saídas relevantes são preservadas para permitir
a consulta dos resultados diretamente pelo GitHub.

Os gráficos também são armazenados em:

`reports/evaluation/figures/`

## Prevenção de vazamento

Os normalizadores são ajustados exclusivamente sobre
os dados de treinamento.

A validação é utilizada para desenvolvimento e seleção.

O conjunto de teste é acessado somente após congelar
os candidatos e as estratégias selecionadas.

Os resultados do teste não devem orientar novos ajustes
dos modelos avaliados.

## TensorBoard

```bash
python -m tensorboard.main --logdir logs/tensorboard
```

Os logs são produzidos durante o treinamento das redes neurais.

## Google Colab

Os notebooks podem ser adaptados para execução no Colab,
mediante instalação das dependências e do pacote do projeto.

## Boas práticas

- Documentar as etapas dos experimentos.
- Preservar a separação cronológica dos dados.
- Utilizar sementes aleatórias controladas.
- Evitar duplicar funcionalidades do pacote principal.
- Registrar os resultados reais dos modelos.
- Evitar caminhos absolutos.
- Executar Ruff antes de versionar os notebooks.
- Preservar a avaliação final.