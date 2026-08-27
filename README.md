# UpliftEdge

**Customer Uplift Modeling & Marketing Campaign Optimization using Causal Machine Learning**

UpliftEdge identifies customers whose behavior is most likely to change **because of a marketing intervention**, rather than simply predicting who is likely to respond.

Traditional predictive models estimate customer response probability. UpliftEdge estimates the incremental treatment effect:

`Uplift = P(Response | Treatment) - P(Response | Control)`

## Live Demo

**[Launch UpliftEdge](https://upliftedge.streamlit.app/)**

Interactive Streamlit dashboard for customer-level uplift analysis and marketing campaign decision simulation.

---

## Problem

Marketing teams often operate with limited campaign budgets. Contacting every customer can waste resources on:

- Customers who would respond anyway
- Customers who are unlikely to respond regardless of intervention
- Customers whose response may decrease after intervention

UpliftEdge prioritizes customers for whom the marketing intervention itself is predicted to make the greatest difference.

---

## Dataset

This project uses the **Hillstrom Email Marketing Dataset**, containing approximately **64,000 customers** from a randomized email marketing experiment.

Original experimental groups:

- Men's Email
- Women's Email
- No Email

For uplift modeling:

- **Treatment:** Customer received an email
- **Control:** Customer received no email
- **Target:** Customer visit (`visit`)

---

## Approach

The end-to-end workflow includes:

1. Exploratory data analysis
2. Treatment/control preprocessing
3. S-Learner modeling
4. T-Learner modeling
5. Customer-level potential outcome estimation
6. Uplift score calculation
7. Qini AUC evaluation
8. Customer segmentation
9. SHAP-based model explainability
10. Budget-based campaign simulation
11. ROI comparison
12. Streamlit dashboard deployment

---

## Model Performance

| Model | Qini AUC |
|---|---:|
| S-Learner | 0.0264 |
| T-Learner | 0.0224 |

The **S-Learner** achieved the stronger Qini AUC and was selected for customer-level uplift estimation.

---

## Customer Segmentation

The 16,000-customer test population was segmented according to predicted response under treatment and control.

| Segment | Customers | Percentage |
|---|---:|---:|
| Persuadable | 6,504 | 40.65% |
| Sure Thing | 4,401 | 27.51% |
| Lost Cause | 5,095 | 31.84% |
| Sleeping Dog | 0 | 0.00% |

### Segment Meaning

**Persuadable**  
Customers whose predicted response improves when contacted.

**Sure Thing**  
Customers predicted to respond even without the intervention.

**Lost Cause**  
Customers unlikely to respond under either treatment or control.

**Sleeping Dog**  
Customers whose predicted response may decrease after receiving the intervention.

---

## Explainability

SHAP analysis was used to identify characteristics with the strongest influence on model predictions.

Important model drivers included:

- New Customer
- Purchase History
- Recency
- Women's Purchases
- Phone Channel
- Rural Location
- Purchase History Segment
- Web Channel
- Men's Purchases

This provides an interpretable view of the model rather than treating uplift predictions as a black box.

---

## Campaign Decision Simulator

The Streamlit dashboard converts uplift predictions into a marketing decision.

Users can modify:

- Percentage of customers to contact
- Cost per contact
- Value per incremental visit

UpliftEdge then compares:

- **Uplift Targeting**
- **Response Targeting**
- **Random Targeting**

### Example Scenario — 30% Targeting Budget

| Strategy | Customers Targeted | Expected Incremental Visits | Estimated Profit | ROI |
|---|---:|---:|---:|---:|
| Uplift Targeting | 4,800 | 277.44 | $748.85 | 15.60% |
| Response Targeting | 4,800 | 245.66 | $113.29 | 2.36% |
| Random Targeting | 4,800 | 201.46 | -$770.80 | -16.06% |

Scenario assumptions:

- Cost per contact: **$1**
- Value per incremental visit: **$20**

> Financial values are adjustable scenario assumptions used to demonstrate the business decision layer. They are not observed campaign economics from the original Hillstrom experiment.

---

## Key Result

Under the 30% targeting scenario, uplift-based targeting produced approximately:

- **76 more expected incremental visits** than random targeting
- **32 more expected incremental visits** than response-based targeting
- **15.60% estimated ROI**, compared with 2.36% for response targeting and -16.06% for random targeting

The results demonstrate how uplift modeling can prioritize customers based on **incremental treatment effect** instead of response probability alone.

---

## Dashboard

UpliftEdge contains two main views.

### Customer Intelligence

Provides:

- Customer uplift segmentation
- Top persuadable customer identification
- Customer-level potential outcomes
- SHAP feature importance
- S-Learner vs. T-Learner evaluation

### Campaign Simulator

Provides:

- Interactive campaign assumptions
- Budget-based customer targeting
- Expected incremental visit comparison
- Estimated profit comparison
- ROI comparison
- Business recommendations

---

## Dashboard Preview

### Customer Intelligence

![Customer Intelligence Dashboard](screenshots/customer_intelligence.png)

### Campaign Decision Simulator

![Campaign Decision Simulator](screenshots/campaign_simulator.png)

---

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Scikit-uplift
- SHAP
- Matplotlib
- Streamlit
- Joblib

---

## Project Structure

```text
UpliftEdge/
│
├── data/
│   ├── shap_importance.csv
│   ├── strategy_comparison.csv
│   └── uplift_results.csv
│
├── models/
│   ├── preprocessor.pkl
│   └── s_learner.pkl
│
├── notebooks/
│   └── uplift_model.ipynb
│
├── screenshots/
│   ├── customer_intelligence.png
│   └── campaign_simulator.png
│
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
└── requirements-model.txt
```

---

## Run Locally

Clone the repository:

```bash
git clone https://github.com/Bhuvana123398/UpliftEdge.git
cd UpliftEdge
```

Install the dashboard dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

For notebook/model-development dependencies:

```bash
pip install -r requirements-model.txt
```

---

## Live Application

**[Open UpliftEdge](https://upliftedge.streamlit.app/)**

## Source Code

**[GitHub Repository](https://github.com/Bhuvana123398/UpliftEdge)**