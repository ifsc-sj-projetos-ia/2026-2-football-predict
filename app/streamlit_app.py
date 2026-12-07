"""Dashboard interativo do FootballPredict AI."""

import pandas as pd
import plotly.express as px
import streamlit as st

from football_predict.config import (
    CLASS_LABELS,
    FIRST_SEASON,
    LAST_SEASON,
)
from football_predict.prediction_features import (
    MatchSnapshot,
    available_seasons,
    build_match_snapshot,
    load_history,
    season_teams,
)
from football_predict.prediction_service import (
    load_frozen_evaluation,
    model_label,
    predict_match,
    prediction_rows,
)


def display_home(selection: dict, final: dict) -> None:
    """Apresenta o projeto e seus principais resultados."""

    st.subheader("Inteligência Artificial aplicada ao futebol")

    st.markdown(
        """
        O FootballPredict AI é um projeto acadêmico desenvolvido
        na disciplina de Introdução à Ciência de Dados e
        Aprendizado de Máquina do IFSC — Campus São José.

        O sistema utiliza dados históricos e estatísticas
        esportivas para estimar probabilidades de resultados
        de partidas do Campeonato Brasileiro Série A.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Temporadas", LAST_SEASON - FIRST_SEASON + 1)
    col2.metric("Características", len(selection["feature_columns"]))
    col3.metric("Candidatos avaliados", len(selection["candidates"]))
    col4.metric("Partidas de teste", final["data"]["test"]["matches"])

    st.divider()

    st.header("Modelo principal")

    name = selection["selected_model"]
    metrics = final["test_metrics"][name]

    st.success(f"Modelo selecionado: {model_label(name)}")

    col1, col2, col3 = st.columns(3)

    col1.metric("Acurácia", f"{metrics['accuracy']:.2%}")
    col2.metric("F1 Macro", f"{metrics['f1_macro']:.4f}")
    col3.metric("Log Loss", f"{metrics['log_loss']:.4f}")

    st.caption(
        "Resultados do conjunto de teste de 2023 a 2025, "
        "utilizando a política padrão de classificação."
    )

    st.divider()

    st.header("Explore o projeto")

    st.markdown(
        """
        **Previsão de partidas:** estime as probabilidades
        de vitória do mandante, empate e vitória do visitante.

        **Análise das equipes:** consulte Elo Rating,
        desempenho recente e confrontos diretos.

        **Desempenho da IA:** explore os resultados dos
        experimentos e compare os modelos implementados.
        """
    )

    st.info(
        "O histórico disponível termina em 2025. "
        "As previsões são retrospectivas ou simulações "
        "hipotéticas dentro do período histórico."
    )


def match_controls(
    history: pd.DataFrame,
    prefix: str,
) -> tuple[int, object, str, str]:
    """Apresenta os controles de seleção de um confronto."""

    seasons = available_seasons(history)

    if not seasons:
        raise ValueError("Não existem temporadas disponíveis.")

    season = st.selectbox(
        "Temporada",
        options=seasons,
        index=len(seasons) - 1,
        key=f"{prefix}_season",
    )

    mode = st.radio(
        "Modalidade",
        options=[
            "Partida histórica",
            "Simulação hipotética",
        ],
        horizontal=True,
        key=f"{prefix}_mode",
    )

    season_frame = history.loc[history["season"] == season]

    if mode == "Partida histórica":
        dates = sorted(season_frame["date"].dt.date.unique().tolist())

        date = st.selectbox(
            "Data da partida",
            options=dates,
            format_func=lambda value: value.strftime("%d/%m/%Y"),
            key=f"{prefix}_historical_date_{season}",
        )

        matches = season_frame.loc[season_frame["date"].dt.date.eq(date)]

        labels = {
            int(match.match_id): (f"{match.home_team} x {match.away_team}")
            for match in matches.itertuples(index=False)
        }

        match_id = st.selectbox(
            "Partida",
            options=list(labels),
            format_func=labels.__getitem__,
            key=f"{prefix}_match_{season}_{date}",
        )

        selected = matches.loc[matches["match_id"] == match_id].iloc[0]

        return (
            int(season),
            date,
            selected["home_team"],
            selected["away_team"],
        )

    date = st.date_input(
        "Data de referência",
        value=season_frame["date"].min().date(),
        min_value=season_frame["date"].min().date(),
        max_value=season_frame["date"].max().date(),
        format="DD/MM/YYYY",
        key=f"{prefix}_simulation_date_{season}",
    )

    teams = season_teams(history, season)

    if len(teams) < 2:
        raise ValueError("A temporada não possui equipes suficientes.")

    col1, col2 = st.columns(2)

    with col1:
        home_team = st.selectbox(
            "Mandante",
            options=teams,
            key=f"{prefix}_home_{season}",
        )

    with col2:
        away_team = st.selectbox(
            "Visitante",
            options=[team for team in teams if team != home_team],
            key=f"{prefix}_away_{season}_{home_team}",
        )

    return int(season), date, home_team, away_team


def result_label(
    target: int,
    snapshot: MatchSnapshot,
) -> str:
    """Apresenta um resultado utilizando os nomes das equipes."""

    labels = {
        0: f"Vitória de {snapshot.home_team}",
        1: "Empate",
        2: f"Vitória de {snapshot.away_team}",
    }

    return labels[target]


def display_prediction(
    history: pd.DataFrame,
    selection: dict,
) -> None:
    """Realiza previsões e compara os candidatos."""

    st.header("Previsão de partidas")

    st.caption(
        "Somente resultados anteriores à data selecionada "
        "são utilizados para construir as características."
    )

    season, date, home_team, away_team = match_controls(
        history,
        prefix="prediction",
    )

    selected_model = selection["selected_model"]

    comparisons = st.multiselect(
        "Modelos adicionais para comparação",
        options=[name for name in selection["ranking"] if name != selected_model],
        default=[
            name
            for name in ("elo_baseline",)
            if name in selection["candidates"] and name != selected_model
        ],
        format_func=model_label,
    )

    rule = st.radio(
        "Política de classificação do modelo principal",
        options=[
            "Maior probabilidade",
            "Política alternativa",
        ],
        horizontal=True,
    )

    st.caption(
        "A política alternativa favorece a identificação de empates "
        "na decisão de classe, sem modificar as probabilidades."
    )

    state_key = "generated_prediction"

    request_key = (
        season,
        date,
        home_team,
        away_team,
        selected_model,
        tuple(comparisons),
    )

    stored = st.session_state.get(state_key)

    # Alterações no confronto ou nos modelos invalidam
    # os resultados anteriores.
    if stored is not None and stored["request"] != request_key:
        st.session_state.pop(state_key, None)
        stored = None

    if st.button(
        "Gerar previsão",
        type="primary",
    ):
        st.session_state.pop(state_key, None)

        with st.spinner("Construindo características e gerando previsões..."):
            snapshot = build_match_snapshot(
                history,
                season,
                date,
                home_team,
                away_team,
            )

            results = predict_match(
                snapshot,
                selection,
                names=[
                    selected_model,
                    *comparisons,
                ],
            )

        stored = {
            "request": request_key,
            "snapshot": snapshot,
            "results": results,
        }

        st.session_state[state_key] = stored

    if stored is None:
        return

    snapshot = stored["snapshot"]
    results = stored["results"]

    result = results[selected_model]

    st.divider()

    st.subheader(f"{home_team} x {away_team}")

    st.caption(
        f"Data de referência: {snapshot.date.strftime('%d/%m/%Y')} — {model_label(selected_model)}"
    )

    columns = st.columns(3)

    for target, column in zip(
        CLASS_LABELS,
        columns,
        strict=True,
    ):
        column.metric(
            result_label(target, snapshot),
            f"{result.probabilities[target]:.2%}",
        )

    most_likely = result_label(
        result.most_likely_class,
        snapshot,
    )

    st.success(f"Resultado mais provável: {most_likely}")

    if result.adjusted_class is not None:
        adjusted = result_label(
            result.adjusted_class,
            snapshot,
        )

        st.info(f"Política alternativa: {adjusted}")

        multiplier = selection["decision_policy"]["draw_multiplier"]

        st.caption(
            f"Multiplicador de empate: {multiplier:.2f}. "
            "A classificação alternativa pode ser diferente "
            "do resultado individualmente mais provável."
        )

        chosen = adjusted if rule == "Política alternativa" else most_likely

        st.markdown(f"**Classificação pela política escolhida:** {chosen}")

    st.subheader("Comparação das probabilidades")

    rows = pd.DataFrame(prediction_rows(results))

    chart = px.bar(
        rows,
        x="Resultado",
        y="Probabilidade",
        color="Modelo",
        barmode="group",
        title="Probabilidades por modelo",
    )

    chart.update_yaxes(
        range=[0, 1],
        tickformat=".0%",
    )

    st.plotly_chart(
        chart,
        use_container_width=True,
    )

    table = rows.pivot(
        index="Modelo",
        columns="Resultado",
        values="Probabilidade",
    ).reindex(columns=list(CLASS_LABELS.values()))

    st.dataframe(
        table.style.format("{:.2%}"),
        use_container_width=True,
    )

    if snapshot.actual_score is not None:
        home_goals, away_goals = snapshot.actual_score

        st.subheader("Resultado histórico")

        st.write(f"**{home_team} {home_goals} x {away_goals} {away_team}**")

        st.caption(
            "O placar verdadeiro foi consultado somente para comparar com a previsão apresentada."
        )

    else:
        st.info(
            "Não existe uma partida registrada para esse confronto "
            "na data selecionada. Trata-se de uma simulação hipotética."
        )


def history_table(
    matches: pd.DataFrame,
    team: str,
) -> pd.DataFrame:
    """Organiza o histórico na perspectiva de uma equipe."""

    rows = []

    for match in matches.itertuples(index=False):
        is_home = match.home_team == team

        goals_for = match.home_goals if is_home else match.away_goals

        goals_against = match.away_goals if is_home else match.home_goals

        if goals_for > goals_against:
            result = "Vitória"
        elif goals_for == goals_against:
            result = "Empate"
        else:
            result = "Derrota"

        rows.append(
            {
                "Data": match.date.strftime("%d/%m/%Y"),
                "Adversário": (match.away_team if is_home else match.home_team),
                "Mando": "Casa" if is_home else "Fora",
                "Placar": f"{goals_for} x {goals_against}",
                "Resultado": result,
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "Data",
            "Adversário",
            "Mando",
            "Placar",
            "Resultado",
        ],
    )


def display_team_analysis(
    history: pd.DataFrame,
) -> None:
    """Apresenta indicadores esportivos anteriores ao confronto."""

    st.header("Análise das equipes")

    season, date, home_team, away_team = match_controls(
        history,
        prefix="analysis",
    )

    snapshot = build_match_snapshot(
        history,
        season,
        date,
        home_team,
        away_team,
    )

    values = snapshot.tabular.X.iloc[0]

    st.subheader(f"{home_team} x {away_team}")

    st.caption("Indicadores calculados antes da data de referência.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {home_team}")

        st.metric(
            "Elo Rating",
            f"{values['home_elo']:.1f}",
        )

        st.metric(
            "Posição na temporada",
            int(values["home_season_position"]),
        )

        st.metric(
            "Aproveitamento — últimas 5 partidas",
            f"{values['home_last_5_points_rate']:.2%}",
        )

        st.dataframe(
            history_table(
                snapshot.home_history,
                home_team,
            ),
            hide_index=True,
            use_container_width=True,
        )

    with col2:
        st.markdown(f"### {away_team}")

        st.metric(
            "Elo Rating",
            f"{values['away_elo']:.1f}",
        )

        st.metric(
            "Posição na temporada",
            int(values["away_season_position"]),
        )

        st.metric(
            "Aproveitamento — últimas 5 partidas",
            f"{values['away_last_5_points_rate']:.2%}",
        )

        st.dataframe(
            history_table(
                snapshot.away_history,
                away_team,
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.divider()

    st.subheader("Comparação dos indicadores recentes")

    comparisons = pd.DataFrame(
        [
            {
                "Indicador": "Média de gols marcados",
                home_team: values["home_last_5_avg_goals_for"],
                away_team: values["away_last_5_avg_goals_for"],
            },
            {
                "Indicador": "Média de gols sofridos",
                home_team: values["home_last_5_avg_goals_against"],
                away_team: values["away_last_5_avg_goals_against"],
            },
            {
                "Indicador": "Pontos por partida na temporada",
                home_team: values["home_season_points_per_game"],
                away_team: values["away_season_points_per_game"],
            },
        ]
    )

    chart_data = comparisons.melt(
        id_vars="Indicador",
        var_name="Equipe",
        value_name="Valor",
    )

    chart = px.bar(
        chart_data,
        x="Indicador",
        y="Valor",
        color="Equipe",
        barmode="group",
    )

    st.plotly_chart(
        chart,
        use_container_width=True,
    )

    st.subheader("Últimos confrontos diretos")

    if snapshot.head_to_head.empty:
        st.info("Não existem confrontos anteriores registrados.")

    else:
        st.dataframe(
            history_table(
                snapshot.head_to_head,
                home_team,
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.caption(
        "O histórico considera exclusivamente partidas da Série A. "
        "As posições são aproximações esportivas e não incluem "
        "eventuais punições administrativas."
    )


def display_performance(
    selection: dict,
    final: dict,
) -> None:
    """Apresenta os resultados congelados da avaliação final."""

    st.header("Desempenho da Inteligência Artificial")

    selected_model = selection["selected_model"]
    metrics = final["test_metrics"][selected_model]

    st.success(f"Modelo selecionado na validação: {model_label(selected_model)}")

    st.caption("Avaliação realizada sobre 1.140 partidas de 2023 a 2025.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Acurácia", f"{metrics['accuracy']:.2%}")
    col2.metric("F1 Macro", f"{metrics['f1_macro']:.4f}")
    col3.metric("Log Loss", f"{metrics['log_loss']:.4f}")
    col4.metric("Brier Score", f"{metrics['brier_score']:.4f}")

    st.subheader("Comparação dos modelos")

    rows = []

    for name in selection["ranking"]:
        values = final["test_metrics"][name]

        rows.append(
            {
                "Identificador": name,
                "Modelo": model_label(name),
                "Acurácia": values["accuracy"],
                "F1 Macro": values["f1_macro"],
                "Log Loss": values["log_loss"],
                "Brier Score": values["brier_score"],
                "Recall empate": values["per_class"]["1"]["recall"],
                "Selecionado": name == selected_model,
            }
        )

    comparison = pd.DataFrame(rows)

    st.dataframe(
        comparison.drop(columns="Identificador").style.format(
            {
                "Acurácia": "{:.2%}",
                "F1 Macro": "{:.4f}",
                "Log Loss": "{:.4f}",
                "Brier Score": "{:.4f}",
                "Recall empate": "{:.2%}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    chart_data = comparison.loc[comparison["Identificador"] != "dummy_most_frequent"]

    chart = px.bar(
        chart_data,
        x="Log Loss",
        y="Modelo",
        color="Selecionado",
        orientation="h",
        height=650,
    )

    chart.update_yaxes(autorange="reversed")

    st.plotly_chart(
        chart,
        use_container_width=True,
    )

    baseline = final["baseline_comparison"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Log Loss — Dummy prior",
        f"{baseline['dummy_prior_log_loss']:.4f}",
    )

    col2.metric(
        "Log Loss — Baseline Elo",
        f"{baseline['elo_log_loss']:.4f}",
    )

    if baseline["improvement_over_elo"] < 0:
        st.info(
            "O baseline Elo apresentou menor Log Loss no teste. "
            "O modelo principal foi preservado porque sua escolha "
            "ocorreu antes da avaliação final."
        )

    st.divider()

    st.subheader("Impacto da política de decisão")

    policy = final["decision_policy"]

    default = policy["default_metrics"]
    adjusted = policy["adjusted_metrics"]

    decision = pd.DataFrame(
        [
            {
                "Política": "Maior probabilidade",
                "Acurácia": default["accuracy"],
                "F1 Macro": default["f1_macro"],
                "Recall empate": default["draw_recall"],
                "Precisão empate": default["draw_precision"],
            },
            {
                "Política": "Alternativa",
                "Acurácia": adjusted["accuracy"],
                "F1 Macro": adjusted["f1_macro"],
                "Recall empate": adjusted["draw_recall"],
                "Precisão empate": adjusted["draw_precision"],
            },
        ]
    )

    st.dataframe(
        decision.style.format(
            {
                "Acurácia": "{:.2%}",
                "F1 Macro": "{:.4f}",
                "Recall empate": "{:.2%}",
                "Precisão empate": "{:.2%}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    matrix_policy = st.radio(
        "Política da matriz de confusão",
        options=[
            "Maior probabilidade",
            "Alternativa",
        ],
        horizontal=True,
    )

    matrix = (
        adjusted["confusion_matrix"]
        if matrix_policy == "Alternativa"
        else default["confusion_matrix"]
    )

    labels = [CLASS_LABELS[target] for target in final["class_ids"]]

    figure = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        labels={
            "x": "Resultado previsto",
            "y": "Resultado real",
        },
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
    )

    st.divider()

    st.subheader("Desempenho por temporada")

    seasons = pd.DataFrame(
        [
            {
                "Temporada": season,
                "Acurácia": values["accuracy"],
                "F1 Macro": values["f1_macro"],
                "Log Loss": values["log_loss"],
            }
            for season, values in sorted(final["selected_model_by_season"].items())
        ]
    )

    chart = px.line(
        seasons,
        x="Temporada",
        y="Log Loss",
        markers=True,
    )

    st.plotly_chart(
        chart,
        use_container_width=True,
    )

    st.dataframe(
        seasons.style.format(
            {
                "Acurácia": "{:.2%}",
                "F1 Macro": "{:.4f}",
                "Log Loss": "{:.4f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Confiabilidade das probabilidades")

    reliability = pd.DataFrame(
        [
            {
                "Resultado": CLASS_LABELS[target],
                "Probabilidade média": row["mean_probability"],
                "Frequência observada": row["observed_frequency"],
                "Partidas": row["count"],
            }
            for target in final["class_ids"]
            for row in final["reliability"][str(target)]
        ]
    )

    chart = px.line(
        reliability,
        x="Probabilidade média",
        y="Frequência observada",
        color="Resultado",
        markers=True,
        hover_data=["Partidas"],
    )

    chart.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Calibração ideal",
        line={"dash": "dash"},
    )

    chart.update_xaxes(range=[0, 1], tickformat=".0%")
    chart.update_yaxes(range=[0, 1], tickformat=".0%")

    st.plotly_chart(
        chart,
        use_container_width=True,
    )

    st.divider()

    st.subheader("Importância dos grupos de características")

    importance = pd.DataFrame(
        [
            {
                "Grupo": name,
                "Aumento do Log Loss": values["mean_log_loss_increase"],
            }
            for name, values in selection["feature_importance"]["groups"].items()
        ]
    )

    chart = px.bar(
        importance,
        x="Aumento do Log Loss",
        y="Grupo",
        orientation="h",
    )

    chart.update_yaxes(autorange="reversed")

    st.plotly_chart(
        chart,
        use_container_width=True,
    )

    st.caption(
        "Importância por permutação calculada sobre o Random Forest "
        "na temporada de 2022. Não representa uma explicação "
        "individual das previsões do XGBoost."
    )


def main(prepare_assets: bool = False) -> None:
    """Configura a aplicação e sua navegação."""

    st.set_page_config(
        page_title="FootballPredict AI",
        page_icon="⚽",
        layout="wide",
    )

    st.title("FootballPredict AI")

    if prepare_assets:
        from football_predict.demo_setup import prepare_demo_assets

        try:
            with st.spinner("Preparando dados e modelos da demonstração..."):
                prepare_demo_assets()
        except (OSError, ValueError, KeyError) as error:
            st.error("Não foi possível preparar os dados da demonstração.")
            st.caption(str(error))
            st.stop()

    st.sidebar.header("Navegação")

    page = st.sidebar.radio(
        "Página",
        options=[
            "Início",
            "Previsão de partidas",
            "Análise das equipes",
            "Desempenho da IA",
        ],
    )

    st.sidebar.divider()

    st.sidebar.caption("Campeonato Brasileiro Série A — 2006 a 2025.")

    try:
        selection, final = load_frozen_evaluation()

        if page == "Início":
            display_home(selection, final)

        elif page == "Desempenho da IA":
            display_performance(selection, final)

        else:
            history = load_history()

            if page == "Previsão de partidas":
                display_prediction(history, selection)
            else:
                display_team_analysis(history)

    except FileNotFoundError as error:
        st.error("Os arquivos necessários ainda não estão disponíveis.")

        st.caption(str(error))

        st.markdown(
            "Prepare os dados e instale os modelos congelados seguindo as instruções do README."
        )

        st.code(
            "python -m football_predict.data_collection\n"
            "python -m football_predict.data_preprocessing\n"
            "python -m football_predict.model_bundle "
            "install tmp/footballpredict-models-v1.zip",
            language="bash",
        )

    except (ValueError, KeyError) as error:
        st.error(f"Não foi possível concluir a operação: {error}")

    st.divider()

    st.caption(
        "Projeto acadêmico e experimental. "
        "As previsões não representam garantias de resultados "
        "nem recomendações de apostas esportivas."
    )


if __name__ == "__main__":
    main()
