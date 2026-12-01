# Notebooks

Este diretório contém os notebooks utilizados para análise
exploratória, preparação dos dados, treinamento e experimentação.

## Notebooks planejados

| Notebook | Finalidade |
| --- | --- |
| `01_data_exploration.ipynb` | Exploração inicial do dataset. |
| `02_data_preprocessing.ipynb` | Limpeza e preparação dos dados. |
| `03_feature_engineering.ipynb` | Construção das características. |
| `04_machine_learning.ipynb` | Experimentos com modelos tradicionais. |
| `05_deep_learning.ipynb` | Experimentos com redes neurais. |
| `06_model_evaluation.ipynb` | Comparação e avaliação dos modelos. |

## Execução local

Com o ambiente virtual ativado e as dependências instaladas:

```bash
jupyter lab
```

## Google Colab

Os notebooks poderão ser adaptados para execução no Google Colab,
especialmente durante os experimentos de Deep Learning.

## Boas práticas

- Utilizar sementes aleatórias controladas.
- Documentar as etapas de processamento.
- Explicar os experimentos realizados.
- Registrar as métricas obtidas.
- Evitar caminhos absolutos específicos de um computador.
- Manter os notebooks executáveis do início ao fim.
- Evitar o uso de informações futuras nas previsões.

Os notebooks devem servir como documentação dos experimentos.

Funcionalidades reutilizáveis deverão ser implementadas
preferencialmente no pacote `football_predict`, dentro de `src/`.