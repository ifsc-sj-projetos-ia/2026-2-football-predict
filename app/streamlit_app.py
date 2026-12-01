"""Interface inicial do FootballPredict AI."""

import streamlit as st

from football_predict.config import CLASS_LABELS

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

st.header("Modelos planejados")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Machine Learning")

    st.markdown(
        """
        - Dummy Classifier
        - Regressão Logística
        - Árvore de Decisão
        - Random Forest
        - XGBoost
        """
    )

with col2:
    st.subheader("Deep Learning")

    st.markdown(
        """
        - Multilayer Perceptron (MLP)
        - Long Short-Term Memory (LSTM)
        - CNN 1D (opcional)
        """
    )

st.divider()

st.header("Status do projeto")

st.warning("Projeto em desenvolvimento. Os datasets e modelos ainda não foram implementados.")

st.caption(
    "Projeto acadêmico e experimental. "
    "As previsões não representam garantias de resultados "
    "nem recomendações de apostas."
)
