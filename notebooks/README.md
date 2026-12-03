# Notebooks

Este diretório contém os notebooks utilizados para análise
exploratória, preparação dos dados, treinamento e experimentação.

## Notebooks do projeto

| Notebook | Finalidade | Status |
| --- | --- | --- |
| `01_data_exploration.ipynb` | Exploração inicial do dataset. | Implementado |
| `02_data_preprocessing.ipynb` | Preparação e análise dos dados limpos. | Implementado |
| `03_feature_engineering.ipynb` | Construção das características. | Implementado |
| `04_machine_learning.ipynb` | Experimentos com modelos tradicionais. | Implementado |
| `05_deep_learning.ipynb` | Experimentos com redes neurais. | Planejado |
| `06_model_evaluation.ipynb` | Comparação e avaliação dos modelos. | Planejado |

## Execução local

Ative o ambiente virtual:

```bash
source .venv/bin/activate
```

Instale as dependências de desenvolvimento, caso necessário:

```bash
python -m pip install -r requirements-dev.txt
```

Execute:

```bash
jupyter lab
```

## Ordem de execução

1. `01_data_exploration.ipynb`
2. `02_data_preprocessing.ipynb`
3. `03_feature_engineering.ipynb`
4. `04_machine_learning.ipynb`

O primeiro notebook realiza a inspeção dos dados originais.

O segundo executa a limpeza, validação e geração dos
relatórios exploratórios.

O terceiro constrói as características históricas,
os conjuntos tabulares e as entradas sequenciais.

O quarto realiza o treinamento dos modelos tradicionais,
a comparação das configurações e a análise dos resultados.

## Dataset utilizado

Campeonato Brasileiro Série A, temporadas de 2006 a 2025.

Fonte: https://github.com/williamorim/brasileirao

Os arquivos de dados são gerados pelos módulos de coleta,
preparação e engenharia de características.

## Modelos tradicionais

O notebook de Machine Learning utiliza os seguintes modelos:

- Dummy Classifier most frequent.
- Dummy Classifier prior.
- Regressão Logística.
- Árvore de Decisão.
- Random Forest.
- XGBoost.

As configurações são selecionadas pelo menor Log Loss
no conjunto de validação.

O relatório de experimentos é armazenado em:

[Resultados de validação](../reports/ml/validation_results.json)

## Prevenção de vazamento

As análises utilizadas para orientar a modelagem devem
considerar os dados de treinamento.

O conjunto de validação é utilizado para seleção de modelos
e ajuste de hiperparâmetros.

O conjunto de teste permanece reservado para a avaliação final.

As características de cada partida devem representar
somente informações anteriores à data da previsão.

Os normalizadores são ajustados somente sobre o treinamento.

## Google Colab

Os notebooks poderão ser adaptados para execução no Google Colab,
especialmente durante os experimentos de Deep Learning.

Para utilizá-los no Colab será necessário clonar o repositório
e instalar o pacote football_predict em um ambiente compatível.

## Boas práticas

- Utilizar sementes aleatórias controladas.
- Documentar as etapas de processamento.
- Explicar os experimentos realizados.
- Registrar as métricas obtidas.
- Evitar caminhos absolutos específicos de um computador.
- Manter os notebooks executáveis do início ao fim.
- Evitar o uso de informações futuras nas previsões.
- Evitar duplicar funcionalidades implementadas no pacote principal.
- Limpar saídas excessivamente grandes antes dos commits.
- Executar Ruff antes de versionar os notebooks.

Os notebooks devem servir como documentação dos experimentos.

Funcionalidades reutilizáveis deverão ser implementadas
preferencialmente no pacote `football_predict`, dentro de `src/`.