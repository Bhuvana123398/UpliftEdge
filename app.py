import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
# PAGE CONFIG
st.set_page_config(
    page_title="UpliftEdge",
    page_icon="📈",
    layout="wide"
)
# LOAD DATA
@st.cache_data
def load_data():
    results = pd.read_csv("data/uplift_results.csv")
    shap_importance = pd.read_csv("data/shap_importance.csv")

    return results, shap_importance
results_df, shap_importance = load_data()
# GLOBAL VALUES
TOTAL_CUSTOMERS = len(results_df)
S_QINI = 0.0264
T_QINI = 0.0224
SELECTED_MODEL = "S-Learner"
segment_counts = (
    results_df["segment"]
    .value_counts()
    .reindex(
        [
            "Persuadable",
            "Sure Thing",
            "Lost Cause",
            "Sleeping Dog"
        ],
        fill_value=0
    )
)
persuadable_count = int(
    segment_counts["Persuadable"]
)
# SIDEBAR
with st.sidebar:
    st.title("UpliftEdge")
    st.caption(
        "Customer Uplift Intelligence"
    )
    st.divider()
    page = st.radio(
        "Navigation",
        [
            "Customer Intelligence",
            "Campaign Simulator"
        ]
    )
    st.divider()
    st.markdown(
        """
        **Model**

        S-Learner

        **Dataset**

        Hillstrom Email Marketing

        **Objective**

        Identify customers whose behavior is most likely
        to change because of marketing intervention.
        """
    )
# PAGE 1
# CUSTOMER INTELLIGENCE
if page == "Customer Intelligence":
    # HERO
    st.title("UpliftEdge")
    st.subheader(
        "Who should we contact — and who should we leave alone?"
    )
    st.write(
        """
        Traditional predictive models estimate who is likely
        to respond.

        **UpliftEdge estimates whose behavior is likely to
        change specifically because they receive the campaign.**

        This helps marketing teams spend limited budget on
        customers where intervention is most likely to make
        a difference.
        """
    )
    st.divider()
    # MAIN METRICS
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Customers Analysed",
            f"{TOTAL_CUSTOMERS:,}"
        )
    with col2:
        st.metric(
            "Persuadable Customers",
            f"{persuadable_count:,}"
        )
    with col3:
        st.metric(
            "Selected Model",
            SELECTED_MODEL
        )
    with col4:
        st.metric(
            "Qini AUC",
            f"{S_QINI:.4f}"
        )
    st.caption(
        f"S-Learner Qini AUC: {S_QINI:.4f} | "
        f"T-Learner Qini AUC: {T_QINI:.4f}"
    )
    st.divider()
    # BUSINESS EXPLANATION
    st.header("The Uplift Idea")
    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown(
            """
            ### Normal prediction

            A normal response model asks:

            **“Who is likely to respond?”**

            The problem is that some customers may have
            responded even without receiving the campaign.

            ### Uplift prediction

            UpliftEdge asks:

            **“Whose response probability changes because
            we contact them?”**

            For every customer:

            `Uplift = P(Response | Treatment) - P(Response | Control)`
            """
        )
    with col2:

        st.info(
            """
            **Example**

            Customer A:

            Response if contacted = 24%

            Response without contact = 11%

            Estimated uplift = +13 percentage points

            This customer is valuable to target because the
            intervention itself is predicted to make a
            meaningful difference.
            """
        )
    st.divider()
    # CUSTOMER SEGMENTATION
    st.header("Customer Segmentation")
    st.write(
        """
        Customers are grouped according to their predicted
        behavior under treatment and control.
        """
    )
    segment_df = pd.DataFrame({
        "Segment": segment_counts.index,
        "Customers": segment_counts.values
    })
    segment_df["Percentage"] = (
        segment_df["Customers"]
        / TOTAL_CUSTOMERS
        * 100
    )
    col1, col2 = st.columns([1, 1.7])
    with col1:
        st.dataframe(
            segment_df.round(2),
            use_container_width=True,
            hide_index=True
        )
    with col2:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(
            segment_df["Segment"],
            segment_df["Customers"]
        )
        ax.set_title(
            "Customer Segment Distribution"
        )
        ax.set_ylabel(
            "Number of Customers"
        )
        ax.tick_params(
            axis="x",
            rotation=15
        )
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    # SEGMENT EXPLANATION
    st.subheader("What do these groups mean?")
    col1, col2 = st.columns(2)
    with col1:
        st.success(
            """
            **Persuadable**

            More likely to respond because of the campaign.

            **Primary targeting group.**
            """
        )
        st.info(
            """
            **Sure Thing**

            Likely to respond even without intervention.

            Spending campaign budget here may be unnecessary.
            """
        )
    with col2:
        st.warning(
            """
            **Lost Cause**

            Unlikely to respond under either treatment or
            control.
            """
        )
        st.error(
            """
            **Sleeping Dog**

            Treatment may reduce response.

            The selected model identified no customers in this
            category on the current test population.
            """
        )
    st.divider()
    # TOP TARGET CUSTOMERS
    st.header("Highest-Priority Customers")
    st.write(
        """
        These customers have the highest estimated treatment
        uplift and would be prioritized first when campaign
        budget is limited.
        """
    )
    persuadables = (
        results_df[
            results_df["segment"] == "Persuadable"
        ]
        .sort_values(
            "uplift_score",
            ascending=False
        )
        .copy()
    )
    display_columns = [
        "recency",
        "history",
        "history_segment",
        "zip_code",
        "channel",
        "prob_if_treated",
        "prob_if_control",
        "uplift_score"
    ]
    display_df = (
        persuadables[display_columns]
        .head(15)
        .copy()
    )
    display_df = display_df.rename(
        columns={
            "recency": "Recency",
            "history": "Customer History",
            "history_segment": "History Segment",
            "zip_code": "Location",
            "channel": "Channel",
            "prob_if_treated": "Response if Contacted",
            "prob_if_control": "Response without Contact",
            "uplift_score": "Estimated Uplift"
        }
    )
    for column in [
        "Response if Contacted",
        "Response without Contact",
        "Estimated Uplift"
    ]:
        display_df[column] = (
            display_df[column] * 100
        )
    st.dataframe(
        display_df.round(2),
        use_container_width=True,
        hide_index=True
    )
    st.caption(
        "Response probabilities and uplift are displayed as percentages."
    )
    st.divider()
    # SHAP
    st.header("Why Does the Model Make These Predictions?")
    st.write(
        """
        SHAP analysis shows which customer characteristics have
        the strongest influence on predicted response under
        treatment.
        """
    )
    top_features = (
        shap_importance
        .sort_values(
            "importance",
            ascending=False
        )
        .head(10)
    )
    feature_name_map = {
        "newbie": "New Customer",
        "treatment": "Treatment",
        "history": "Purchase History",
        "recency": "Recency",
        "womens": "Women's Purchases",
        "channel_Phone": "Phone Channel",
        "zip_code_Rural": "Rural Location",
        "history_segment_1) $0 - $100": "History: $0–$100",
        "channel_Web": "Web Channel",
        "mens": "Men's Purchases",
        "zip_code_Urban": "Urban Location",
        "history_segment_2) $100 - $200": "History: $100–$200",
        "zip_code_Surburban": "Suburban Location",
        "history_segment_4) $350 - $500": "History: $350–$500",
        "history_segment_3) $200 - $350": "History: $200–$350",
        "history_segment_5) $500 - $750": "History: $500–$750",
        "history_segment_7) $1,000 +": "History: $1,000+",
        "history_segment_6) $750 - $1,000": "History: $750–$1,000",
        "channel_Multichannel": "Multichannel"
    }
    top_features = top_features.copy()
    top_features["feature"] = (
        top_features["feature"]
        .replace(feature_name_map)
    )
    col1, col2 = st.columns([1.4, 1])
    with col1:

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.barh(
            top_features["feature"][::-1],
            top_features["importance"][::-1]
        )

        ax.set_title(
            "Top Model Drivers"
        )

        ax.set_xlabel(
            "Mean Absolute SHAP Value"
        )
        from matplotlib.ticker import FormatStrFormatter

        ax.xaxis.set_major_formatter(
            FormatStrFormatter("%.3f")
        )
        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)
    with col2:

        st.markdown(
            """
            ### Interpretation

            Features such as customer history, recency,
            new-customer status, channel and previous shopping
            behavior influence the model's treatment-response
            prediction.

            SHAP makes the model easier to explain rather than
            treating the uplift prediction as a black box.
            """
        )
    st.divider()
    # MODEL PERFORMANCE
    st.header("Model Selection")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "S-Learner Qini AUC",
            f"{S_QINI:.4f}"
        )
    with col2:
        st.metric(
            "T-Learner Qini AUC",
            f"{T_QINI:.4f}"
        )
    with col3:
        st.metric(
            "Selected Model",
            SELECTED_MODEL
        )
    st.success(
        """
        S-Learner achieved the stronger Qini AUC and was
        selected for customer-level uplift estimation.
        """
    )
# PAGE 2
# CAMPAIGN SIMULATOR
elif page == "Campaign Simulator":
    # HEADER
    st.title("Campaign Decision Simulator")
    st.subheader(
        "Turn uplift predictions into a marketing decision."
    )
    st.write(
        """
        Imagine the company cannot contact every customer.

        Select the available campaign budget and financial
        assumptions below. UpliftEdge will compare three
        targeting strategies and show which one produces the
        strongest expected incremental impact.
        """
    )
    st.divider()
    # INPUT CONTROLS
    st.header("Campaign Assumptions")
    col1, col2, col3 = st.columns(3)
    with col1:
        budget_percentage = st.slider(
            "Customers to Contact (%)",
            min_value=5,
            max_value=100,
            value=30,
            step=5
        )
    with col2:
        contact_cost = st.number_input(
            "Cost per Contact (USD)",
            min_value=0.0,
            value=1.0,
            step=0.5
        )
    with col3:
        visit_value = st.number_input(
            "Value per Incremental Visit (USD)",
            min_value=0.0,
            value=20.0,
            step=5.0
        )
    # NUMBER TO TARGET
    n_target = int(
        TOTAL_CUSTOMERS
        * budget_percentage
        / 100
    )
    st.info(
        f"""
        With a **{budget_percentage}% budget**, the company can
        contact **{n_target:,} of {TOTAL_CUSTOMERS:,} customers**.
        """
    )
    # STRATEGIES
    uplift_selected = (
        results_df
        .sort_values(
            "uplift_score",
            ascending=False
        )
        .head(n_target)
    )
    response_selected = (
        results_df
        .sort_values(
            "prob_if_treated",
            ascending=False
        )
        .head(n_target)
    )
    random_selected = (
        results_df
        .sample(
            n=n_target,
            random_state=42
        )
    )
    # CALCULATION
    def calculate_strategy(
        data,
        strategy_name
    ):
        incremental_visits = (
            data["uplift_score"].sum()
        )
        campaign_cost = (
            len(data) * contact_cost
        )
        incremental_value = (
            incremental_visits
            * visit_value
        )
        profit = (
            incremental_value
            - campaign_cost
        )
        if campaign_cost > 0:

            roi = (
                profit
                / campaign_cost
            ) * 100

        else:

            roi = 0

        return {
            "Strategy": strategy_name,
            "Customers Targeted": len(data),
            "Incremental Visits":
                incremental_visits,
            "Estimated Profit":
                profit,
            "ROI":
                roi
        }


    strategy_df = pd.DataFrame([
        calculate_strategy(
            uplift_selected,
            "Uplift Targeting"
        ),

        calculate_strategy(
            response_selected,
            "Response Targeting"
        ),

        calculate_strategy(
            random_selected,
            "Random Targeting"
        )
    ])
    uplift_row = strategy_df[
        strategy_df["Strategy"]
        == "Uplift Targeting"
    ].iloc[0]
    response_row = strategy_df[
        strategy_df["Strategy"]
        == "Response Targeting"
    ].iloc[0]
    random_row = strategy_df[
        strategy_df["Strategy"]
        == "Random Targeting"
    ].iloc[0]
    st.divider()
    st.header("Recommended Strategy")
    st.success(
        "Uplift Targeting"
    )
    additional_random = (
        uplift_row["Incremental Visits"]
        -
        random_row["Incremental Visits"]
    )
    additional_response = (
        uplift_row["Incremental Visits"]
        -
        response_row["Incremental Visits"]
    )
    st.write(
        f"""
        At the current budget level, uplift targeting is
        expected to generate **{additional_random:.1f} more
        incremental visits than random targeting** and
        **{additional_response:.1f} more than response-based
        targeting**.
        """
    )
    st.subheader("Uplift Strategy Results")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Customers Contacted",
            f"{int(uplift_row['Customers Targeted']):,}"
        )
    with col2:
        st.metric(
            "Incremental Visits",
            f"{uplift_row['Incremental Visits']:.1f}"
        )
    with col3:
        st.metric(
            "Estimated Profit",
            f"USD {uplift_row['Estimated Profit']:,.2f}"
        )
    with col4:
        st.metric(
            "Estimated ROI",
            f"{uplift_row['ROI']:.2f}%"
        )
    st.divider()
    # COMPARISON TABLE
    st.header("Strategy Comparison")
    table_df = strategy_df.copy()
    table_df.columns = [
        "Strategy",
        "Customers Targeted",
        "Expected Incremental Visits",
        "Estimated Profit (USD)",
        "ROI (%)"
    ]
    st.dataframe(
        table_df.round(2),
        use_container_width=True,
        hide_index=True
    )
    # INCREMENTAL VISITS CHART
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(
            "Incremental Visits"
        )
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(
            strategy_df["Strategy"],
            strategy_df["Incremental Visits"]
        )
        ax.set_ylabel(
            "Expected Incremental Visits"
        )
        ax.tick_params(
            axis="x",
            rotation=15
        )
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
    # ROI CHART
    with col2:
        st.subheader(
            "Estimated ROI"
        )
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(
            strategy_df["Strategy"],
            strategy_df["ROI"]
        )
        ax.axhline(
            0,
            linewidth=1
        )
        ax.set_ylabel(
            "ROI (%)"
        )
        ax.tick_params(
            axis="x",
            rotation=15
        )

        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)
    # WHY UPLIFT WINS
    st.divider()
    st.header("Why Uplift Targeting Performs Better")
    col1, col2, col3 = st.columns(3)
    with col1:

        st.info(
            """
            ### Response Targeting

            Selects customers with the highest predicted
            response probability.

            But some of them may respond even without receiving
            the campaign.
            """
        )
    with col2:
        st.warning(
            """
            ### Random Targeting

            Ignores customer-level treatment effects.

            Campaign budget may therefore be spent on customers
            who gain little from intervention.
            """
        )
    with col3:
        st.success(
            """
            ### Uplift Targeting

            Prioritizes customers with the highest estimated
            incremental response caused by treatment.

            This makes the campaign more efficient.
            """
        )
    # BUSINESS SUMMARY
    st.divider()
    st.header("Decision Summary")
    st.success(
        f"""
        **Recommended action: prioritize customers by uplift.**

        With a **{budget_percentage}% campaign budget**,
        UpliftEdge selects the top **{n_target:,} customers**
        according to estimated treatment effect.

        Under the current assumptions of
        **USD {contact_cost:.2f} per contact** and
        **USD {visit_value:.2f} per incremental visit**,
        uplift targeting produces an estimated
        **{uplift_row['ROI']:.2f}% ROI** and
        **USD {uplift_row['Estimated Profit']:,.2f} profit**.
        """
    )
    st.caption(
        """
        Financial values are adjustable scenario assumptions
        used to demonstrate the business decision layer.
        They are not observed financial outcomes from the
        original Hillstrom dataset.
        """
    )
# FOOTER
st.divider()
st.caption(
    """
    UpliftEdge | Hillstrom Email Marketing Dataset |
    S-Learner & T-Learner | Qini Evaluation |
    SHAP Explainability
    """
)