"""Interface inicial do FootballPredict AI."""

import streamlit as st

from football_predict.config import (
    CLASS_LABELS,
    FIRST_SEASON,
    LAST_SEASON,
)

st.set_page_config(
    page_title="FootballPredict AI",
    page_icon="⚽",
    layout="wide",
)

st.title("FootballPredict AI")

st.subheader("Previsão de resultados de futebol com Inteligência Artificial")

st.markdown(
    """
    O FootballPredict AI é um projeto acadêmico desenvolvido
    na disciplina de Introdução à Ciência de Dados e
    Aprendizado de Máquina do IFSC - Campus São José.

    O objetivo é utilizar dados históricos e estatísticas
    esportivas para estimar probabilidades de resultados
    de partidas de futebol.
    """
)

st.divider()

st.header("Dataset selecionado")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Campeonato",
        "Série A",
    )

with col2:
    st.metric(
        "Período histórico",
        f"{FIRST_SEASON}–{LAST_SEASON}",
    )

with col3:
    st.metric(
        "Temporadas",
        LAST_SEASON - FIRST_SEASON + 1,
    )

st.markdown("Fonte: [brasileirao — William Amorim](https://github.com/williamorim/brasileirao)")

st.divider()

st.header("Resultados possíveis")

colunas = st.columns(len(CLASS_LABELS))

for coluna, descricao in zip(
    colunas,
    CLASS_LABELS.values(),
    strict=True,
):
    with coluna:
        st.info(descricao)

st.divider()

st.header("Modelos do projeto")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Machine Learning")

    st.success("Implementado")

    st.markdown(
        """
        - Dummy Classifier — most frequent
        - Dummy Classifier — prior
        - Regressão Logística
        - Árvore de Decisão
        - Random Forest
        - XGBoost
        """
    )

with col2:
    st.subheader("Deep Learning")

    st.success("Implementado")

    st.markdown(
        """
        - Multilayer Perceptron (MLP)
        - Long Short-Term Memory (LSTM)
        - LSTM híbrida
        """
    )

st.divider()

st.header("Experimentos de avaliação")

st.markdown(
    """
    - Baseline baseado em Elo Rating.
    - Balanceamento das classes.
    - Redução de características.
    - Ensemble de classificadores.
    - Calibração das probabilidades.
    - Avaliação das políticas de decisão.
    - Avaliação final nas temporadas de 2023 a 2025.
    """
)

st.divider()

st.header("Status do projeto")

st.success("Coleta, limpeza e análise exploratória dos dados implementadas.")

st.success("Engenharia de características implementada.")

st.success("Treinamento de Machine Learning e Deep Learning implementado.")

st.success("Experimentos e avaliação final dos modelos concluídos.")

st.warning(
    "Projeto em desenvolvimento. "
    "A interface interativa de previsão será implementada "
    "na próxima etapa."
)

st.caption(
    "Projeto acadêmico e experimental. "
    "As previsões não representam garantias de resultados "
    "nem recomendações de apostas."
)
