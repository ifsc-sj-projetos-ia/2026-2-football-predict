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
| `05_deep_learning.ipynb` | Experimentos com redes neurais. | Implementado |
| `06_model_evaluation.ipynb` | Comparação e avaliação final. | Planejado |

## Execução local

Ative o ambiente virtual:

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-deep-learning.txt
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
5. `05_deep_learning.ipynb`

O primeiro notebook realiza a inspeção dos dados originais.

O segundo executa a limpeza, validação e geração dos
relatórios exploratórios.

O terceiro constrói as características históricas,
os conjuntos tabulares e as entradas sequenciais.

O quarto realiza o treinamento dos classificadores
tradicionais e a análise das métricas.

O quinto realiza experimentos com redes neurais e compara
seus resultados com os modelos tradicionais.

## Dataset utilizado

Campeonato Brasileiro Série A, temporadas de 2006 a 2025.

Fonte: https://github.com/williamorim/brasileirao

Os arquivos são gerados pelos módulos de coleta,
preparação e engenharia de características.

## Modelos tradicionais

- Dummy Classifier most frequent.
- Dummy Classifier prior.
- Regressão Logística.
- Árvore de Decisão.
- Random Forest.
- XGBoost.

[Resultados de validação](../reports/ml/validation_results.json)

## Redes neurais

- Multilayer Perceptron.
- Long Short-Term Memory.
- LSTM híbrida.

O notebook permite repetir o treinamento ou reutilizar
o relatório existente.

[Resultados de validação](../reports/dl/validation_results.json)

## Prevenção de vazamento

As análises utilizadas para orientar a modelagem devem
considerar os dados de treinamento e validação.

O conjunto de teste permanece reservado para a avaliação final.

As características representam somente informações anteriores
à data de cada previsão.

Os normalizadores são ajustados exclusivamente sobre
o conjunto de treinamento.

Os identificadores SHA-256 são utilizados para verificar
a equivalência dos dados durante as comparações.

## TensorBoard

```bash
python -m tensorboard.main --logdir logs/tensorboard
```

Os logs são gerados durante os experimentos de Deep Learning.

## Google Colab

Os notebooks poderão ser adaptados para execução no Google Colab.

Para isso, será necessário clonar o repositório e instalar
o pacote football_predict e suas dependências compatíveis.

## Boas práticas

- Utilizar sementes aleatórias controladas.
- Documentar os experimentos realizados.
- Registrar as métricas obtidas.
- Evitar caminhos absolutos específicos de um computador.
- Manter os notebooks executáveis do início ao fim.
- Evitar o uso de informações futuras nas previsões.
- Reutilizar as funcionalidades do pacote principal.
- Limpar saídas excessivamente grandes antes dos commits.
- Executar Ruff antes de versionar os notebooks.

Funcionalidades reutilizáveis devem ser implementadas
preferencialmente no pacote `football_predict`, dentro de `src/`.