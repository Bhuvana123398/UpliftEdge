# UpliftEdge

UpliftEdge is a causal machine learning project designed to identify customers whose behavior is most likely to change because of a marketing intervention.

Traditional predictive models estimate who is likely to respond. UpliftEdge instead estimates the incremental effect of treatment:

`Uplift = P(Response | Treatment) - P(Response | Control)`

## Problem

Marketing teams often have limited campaign budgets. Contacting every customer can waste money on:

- customers who would respond anyway
- customers who are unlikely to respond
- customers who may react negatively to intervention

UpliftEdge helps prioritize customers where the intervention itself is expected to make the biggest difference.

## Dataset

Hillstrom Email Marketing Dataset

The dataset contains approximately 64,000 customers from a randomized email marketing experiment.

Treatment groups:
- Men's Email
- Women's Email
- No Email

For this project:
- Email received = Treatment
- No Email = Control
- Visit = Target outcome

## Approach

The project includes:

- Exploratory data analysis
- Treatment/control preprocessing
- S-Learner uplift model
- T-Learner uplift model
- Qini AUC evaluation
- Customer-level uplift prediction
- Customer segmentation
- SHAP explainability
- Budget-based campaign simulation
- ROI comparison
- Streamlit dashboard

## Model Performance

| Model | Qini AUC |
|---|---:|
| S-Learner | 0.0264 |
| T-Learner | 0.0224 |

The S-Learner achieved the stronger Qini AUC and was selected as the final model.

## Customer Segmentation

The test population was segmented into:

| Segment | Customers |
|---|---:|
| Persuadable | 6,504 |
| Sure Thing | 4,401 |
| Lost Cause | 5,095 |
| Sleeping Dog | 0 |

### Segment Meaning

**Persuadable**  
Customers whose predicted response improves when contacted.

**Sure Thing**  
Customers likely to respond even without the campaign.

**Lost Cause**  
Customers unlikely to respond under either scenario.

**Sleeping Dog**  
Customers whose predicted response may decrease after treatment.

## Business Simulation

Under a 30% campaign budget:

| Strategy | Customers | Incremental Visits | Estimated Profit | ROI |
|---|---:|---:|---:|---:|
| Uplift Targeting | 4,800 | 277.44 | $748.85 | 15.60% |
| Response Targeting | 4,800 | 245.66 | $113.29 | 2.36% |
| Random Targeting | 4,800 | 201.46 | -$770.80 | -16.06% |

Assumptions:

- Cost per contact: $1
- Value per incremental visit: $20

These financial values are demonstration assumptions and are not observed campaign economics from the original dataset.

## Key Result

With a 30% targeting budget, uplift-based targeting generated approximately:

- 76 more expected incremental visits than random targeting
- 32 more expected incremental visits than response-based targeting

This demonstrates how uplift modeling can improve marketing efficiency by targeting customers based on incremental treatment effect rather than response probability alone.

## Explainability

SHAP was used to identify important drivers of model predictions.

Important features included:

- New Customer
- Purchase History
- Recency
- Women's Purchases
- Phone Channel
- Rural Location
- Web Channel
- Men's Purchases

## Dashboard

The Streamlit application contains two pages:

### Customer Intelligence

Shows:

- customer segments
- top persuadable customers
- SHAP feature importance
- model comparison

### Campaign Simulator

Allows the user to modify:

- percentage of customers to contact
- cost per contact
- value per incremental visit

The application dynamically recalculates expected incremental visits, profit and ROI.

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

## Project Structure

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
├── .gitignore
├── app.py
├── README.md
└── requirements.txt