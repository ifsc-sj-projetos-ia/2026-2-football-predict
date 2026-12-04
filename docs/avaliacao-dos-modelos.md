# Avaliação dos Modelos — FootballPredict AI

## 1. Objetivo

Comparar os modelos tradicionais de Machine Learning,
as redes neurais e estratégias adicionais de melhoria
das previsões probabilísticas de futebol.

## 2. Metodologia experimental

| Etapa | Temporadas | Partidas |
| --- | --- | ---: |
| Treinamento | 2006–2019 | 5319 |
| Ajustes adicionais | 2020–2021 | 760 |
| Seleção | 2022 | 380 |
| Teste final | 2023–2025 | 1140 |

Os modelos originais foram treinados sobre as temporadas
de 2006 a 2019 e utilizaram 2020 a 2022 para seleção
de hiperparâmetros ou melhores épocas.

Os experimentos adicionais utilizam 2020 e 2021 para
ajustar temperaturas e políticas de decisão.

A temporada de 2022 é utilizada para comparar as estratégias.

Como os modelos originais já utilizaram essa temporada,
a seleção não representa uma avaliação independente.

O conjunto de teste permanece reservado até o congelamento
dos modelos e das estratégias selecionadas.

## 3. Modelos originais

São preservados os nove modelos implementados anteriormente:

- Dummy most frequent.
- Dummy prior.
- Regressão Logística.
- Árvore de Decisão.
- Random Forest.
- XGBoost.
- MLP.
- LSTM.
- LSTM híbrida.

## 4. Experimentos adicionais

### 4.1. Baseline baseado em Elo

Regressão Logística que utiliza exclusivamente a diferença
de Elo entre mandante e visitante.

Esse modelo permite avaliar o benefício das demais
características esportivas.

### 4.2. Pesos balanceados

São implementadas novas versões da Regressão Logística,
Random Forest e XGBoost.

Os pesos são calculados inversamente à frequência das
classes no conjunto de treinamento.

O objetivo é investigar o desempenho das classes
menos previstas.

O uso de pesos pode modificar a interpretação das
probabilidades, tornando necessária sua avaliação.

### 4.3. Redução de características

Uma nova versão da Regressão Logística é treinada
sem as 14 características de confrontos diretos.

O modelo utiliza 81 características numéricas.

O experimento investiga a contribuição dessas informações.

### 4.4. Ensemble

As probabilidades do Random Forest, XGBoost e LSTM híbrida
são combinadas utilizando média aritmética.

Os três modelos recebem pesos iguais.

### 4.5. Calibração por temperatura

São avaliadas transformações por temperatura nas
probabilidades de sete candidatos.

As temperaturas são selecionadas pelo menor Log Loss
em 2020 e 2021.

A temperatura igual a um preserva as probabilidades.

Temperaturas maiores suavizam as probabilidades.

Temperaturas menores aumentam sua concentração.

A transformação não modifica os pesos dos modelos originais.

Uma redução do Log Loss não garante, isoladamente,
calibração perfeita das probabilidades.

## 5. Candidatos

| Grupo | Quantidade |
| --- | ---: |
| Modelos originais | 9 |
| Baseline Elo | 1 |
| Modelos balanceados | 3 |
| Modelo sem confrontos diretos | 1 |
| Ensemble | 1 |
| Versões calibradas | 7 |
| Total | 22 |

## 6. Política de decisão

A classificação padrão utiliza a classe com maior
probabilidade.

Uma política alternativa multiplica a pontuação de decisão
da classe de empate por um fator positivo.

O multiplicador é selecionado pelo F1 Macro em 2020 e 2021.

A política alternativa é mantida quando melhora o F1 Macro
do modelo selecionado em 2022.

Caso contrário, a regra padrão permanece.

Essa transformação é aplicada somente à decisão de classe.

As probabilidades apresentadas ao usuário não são alteradas.

As métricas probabilísticas e as métricas da política
de decisão são registradas separadamente.

## 7. Importância das características

A importância por permutação é calculada utilizando
o Random Forest original sobre a temporada de 2022.

As características são organizadas em grupos esportivos.

Cada grupo é embaralhado três vezes.

O aumento médio do Log Loss representa o impacto
da perturbação sobre o modelo.

A análise não demonstra causalidade e pode ser influenciada
pela correlação entre características.

## 8. Seleção do modelo

A seleção utiliza exclusivamente o menor Log Loss
na temporada de 2022.

Em caso de empate, utiliza-se o identificador do modelo
como critério determinístico de desempate.

A decisão é registrada antes da avaliação final.

São armazenados:

- Identificadores dos dados.
- Identificadores dos modelos.
- Configurações dos candidatos.
- Temperaturas selecionadas.
- Métricas de seleção.
- Ranking dos modelos.
- Política de decisão.
- Importância dos grupos de características.

Relatório:

[Seleção dos modelos](../reports/evaluation/selection.json)

## 9. Avaliação final

Os modelos congelados são avaliados nas temporadas
de 2023 a 2025.

Não são realizados novos treinamentos.

O desempenho dos demais candidatos é registrado para
comparação, mas não altera o modelo selecionado.

O relatório inclui:

- Métricas probabilísticas.
- Métricas por classe.
- Matrizes de confusão.
- Desempenho por temporada do modelo selecionado.
- Comparação com baselines.
- Política de decisão.
- Diagramas de confiabilidade.

Relatório:

[Resultados do teste final](../reports/evaluation/test_results.json)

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

## 10. Gráficos

- [Comparação do Log Loss](../reports/evaluation/figures/log_loss_comparison.png)
- [Importância das características](../reports/evaluation/figures/feature_importance.png)
- [Políticas de decisão](../reports/evaluation/figures/decision_policy.png)
- [Matriz de confusão](../reports/evaluation/figures/confusion_matrix.png)
- [Calibração](../reports/evaluation/figures/calibration.png)
- [Desempenho por temporada](../reports/evaluation/figures/season_performance.png)

Notebook:

[Avaliação final](../notebooks/06_model_evaluation.ipynb)

## 11. Execução

Com os modelos originais e os datasets disponíveis:

```bash
python -m football_predict.model_evaluation select
```

Registrar a seleção antes da avaliação final.

Posteriormente:

```bash
python -m football_predict.model_evaluation test
```

Esses comandos representam a execução original dos
experimentos.

A seleção não deve ser alterada após o acesso ao teste.

Para reproduzir os experimentos em outro ambiente,
utilize diretórios separados para os relatórios e modelos.

Pequenas diferenças entre ambientes podem produzir
artefatos com identificadores diferentes.

Os modelos utilizados na execução original devem ser
preservados para reproduzir exatamente a avaliação congelada.

## 12. Limitações

- A quantidade de exemplos de treinamento é limitada.
- Os modelos utilizam principalmente resultados históricos.
- A validação original já incluiu 2022.
- As partidas apresentam mudanças de comportamento temporal.
- Os empates representam uma classe de difícil previsão.
- O balanceamento não garante melhoria probabilística.
- A calibração pode variar entre temporadas.
- Não foi realizada uma análise formal de significância
  estatística entre todos os candidatos.
- A qualidade das previsões depende das informações disponíveis.

## 13. Próximas etapas

Implementar uma interface interativa que utilize o modelo
selecionado e as transformações registradas.

Apresentar probabilidades, histórico esportivo e limitações.

Concluir a documentação acadêmica e a apresentação.